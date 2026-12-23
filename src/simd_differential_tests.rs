//! Randomized differential tests: every AVX2 and AVX-512 kernel against the scalar reference
//! on random and boundary inputs (coefficient extremes, random buffer lengths and fill levels),
//! the batched Keccak wrappers against the scalar sponge, and the scalar sponge against the
//! `shake` crate with random absorb/squeeze chunking.
//!
//! `FAST_ML_DSA_FUZZ_ITERS=<n>` sets the iteration count (default 2000, or 2 under Miri).
//! Run with `CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true` and
//! `CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true` to also trap on arithmetic overflow.
#![allow(clippy::all)]
extern crate std;

use crate::{
    keccak, packing,
    poly::{GAMMA2_32, GAMMA2_88, Poly, Q},
    simd::{avx2, avx512, scalar},
};
use std::vec::Vec;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, lo: i64, hi: i64) -> i32 {
        (lo + (self.next() % ((hi - lo + 1) as u64)) as i64) as i32
    }
    fn fill(&mut self, b: &mut [u8]) {
        for c in b.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            let n = c.len();
            c.copy_from_slice(&v[..n]);
        }
    }
}

struct Backend {
    name: &'static str,
    ntt: unsafe fn(&mut Poly),
    inv_tomont: unsafe fn(&mut Poly),
    inv_std: unsafe fn(&mut Poly),
    pmul: unsafe fn(&Poly, &Poly, &mut Poly),
    pacc: unsafe fn(&[Poly], &[Poly], &mut Poly),
    pacc_sub: unsafe fn(&[Poly], &[Poly], &Poly, &Poly, &mut Poly),
    add: unsafe fn(&Poly, &Poly, &mut Poly),
    sub: unsafe fn(&Poly, &Poly, &mut Poly),
    reduce32: unsafe fn(&mut Poly),
    caddq: unsafe fn(&mut Poly),
    p2r: unsafe fn(&Poly, &mut Poly, &mut Poly),
    dec32: unsafe fn(&Poly, &mut Poly, &mut Poly),
    dec88: unsafe fn(&Poly, &mut Poly, &mut Poly),
    mh32: unsafe fn(&Poly, &Poly, &mut [u8], usize) -> usize,
    mh88: unsafe fn(&Poly, &Poly, &mut [u8], usize) -> usize,
    uh32: unsafe fn(&Poly, &[u8], &mut Poly),
    uh88: unsafe fn(&Poly, &[u8], &mut Poly),
    chknorm: unsafe fn(&Poly, i32) -> bool,
    rej_u: unsafe fn(&mut [i32; 256], usize, &[u8]) -> usize,
    rej_e2: unsafe fn(&mut [i32; 256], usize, &[u8]) -> usize,
    rej_e4: unsafe fn(&mut [i32; 256], usize, &[u8]) -> usize,
    pack_z18: unsafe fn(&Poly, &mut [u8]),
    unpack_z18: unsafe fn(&[u8], &mut Poly),
    pack_z20: unsafe fn(&Poly, &mut [u8]),
    unpack_z20: unsafe fn(&[u8], &mut Poly),
    pack_w1_4: unsafe fn(&Poly, &mut [u8]),
    pack_w1_6: unsafe fn(&Poly, &mut [u8]),
    unpack_t1: unsafe fn(&[u8], &mut Poly),
}

fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

fn has_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl")
}

/// Backends the host CPU can run. A missing AVX2 is an error when `FAST_ML_DSA_REQUIRE_SIMD`
/// is set to a non-empty value; a missing AVX-512 is only reported, because hosted CI
/// runners do not guarantee it.
fn backends() -> Vec<Backend> {
    if !has_avx2() {
        let msg = "[SKIPPED] simd_differential_tests: host CPU lacks avx2";
        if std::env::var_os("FAST_ML_DSA_REQUIRE_SIMD").is_some_and(|v| !v.is_empty()) {
            panic!("{msg}");
        }
        std::eprintln!("{msg}");
    }
    if !has_avx512() {
        std::eprintln!("[SKIPPED] simd_differential_tests: host CPU lacks avx512f/vl/dq/bw, AVX-512 kernels not compared");
    }
    all_backends()
        .into_iter()
        .filter(|b| match b.name {
            "avx2" => has_avx2(),
            _ => has_avx512(),
        })
        .collect()
}

fn all_backends() -> Vec<Backend> {
    std::vec![
        Backend {
            name: "avx2",
            ntt: avx2::ntt_avx2,
            inv_tomont: avx2::inv_ntt_tomont_avx2,
            inv_std: avx2::inv_ntt_std_avx2,
            pmul: avx2::pointwise_mul_avx2,
            pacc: avx2::pointwise_mul_acc_avx2,
            pacc_sub: avx2::pointwise_mul_acc_sub_avx2,
            add: avx2::poly_add_avx2,
            sub: avx2::poly_sub_avx2,
            reduce32: avx2::reduce32_poly_avx2,
            caddq: avx2::caddq_poly_avx2,
            p2r: avx2::power2round_avx2,
            dec32: avx2::decompose_32_avx2,
            dec88: avx2::decompose_88_avx2,
            mh32: avx2::make_hint_32_avx2,
            mh88: avx2::make_hint_88_avx2,
            uh32: avx2::use_hint_32_avx2,
            uh88: avx2::use_hint_88_avx2,
            chknorm: avx2::chknorm_avx2,
            rej_u: avx2::rej_uniform_avx2,
            rej_e2: avx2::rej_eta2_avx2,
            rej_e4: avx2::rej_eta4_avx2,
            pack_z18: avx2::pack_z18_avx2,
            unpack_z18: avx2::unpack_z18_avx2,
            pack_z20: avx2::pack_z20_avx2,
            unpack_z20: avx2::unpack_z20_avx2,
            pack_w1_4: avx2::pack_w1_4_avx2,
            pack_w1_6: avx2::pack_w1_6_avx2,
            unpack_t1: avx2::unpack_t1_shiftl13_avx2,
        },
        Backend {
            name: "avx512",
            ntt: avx512::ntt_avx512,
            inv_tomont: avx512::inv_ntt_tomont_avx512,
            inv_std: avx512::inv_ntt_std_avx512,
            pmul: avx512::pointwise_mul_avx512,
            pacc: avx512::pointwise_mul_acc_avx512,
            pacc_sub: avx512::pointwise_mul_acc_sub_avx512,
            add: avx512::poly_add_avx512,
            sub: avx512::poly_sub_avx512,
            reduce32: avx512::reduce32_poly_avx512,
            caddq: avx512::caddq_poly_avx512,
            p2r: avx512::power2round_avx512,
            dec32: avx512::decompose_32_avx512,
            dec88: avx512::decompose_88_avx512,
            mh32: avx512::make_hint_32_avx512,
            mh88: avx512::make_hint_88_avx512,
            uh32: avx512::use_hint_32_avx512,
            uh88: avx512::use_hint_88_avx512,
            chknorm: avx512::chknorm_avx512,
            rej_u: avx512::rej_uniform_avx512,
            rej_e2: avx512::rej_eta2_avx512,
            rej_e4: avx512::rej_eta4_avx512,
            pack_z18: avx512::pack_z18_avx512,
            unpack_z18: avx512::unpack_z18_avx512,
            pack_z20: avx512::pack_z20_avx512,
            unpack_z20: avx512::unpack_z20_avx512,
            pack_w1_4: avx512::pack_w1_4_avx512,
            pack_w1_6: avx512::pack_w1_6_avx512,
            unpack_t1: avx512::unpack_t1_shiftl13_avx512,
        },
    ]
}

fn iters() -> usize {
    std::env::var("FAST_ML_DSA_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if cfg!(miri) { 2 } else { 2000 })
}

/// Random polynomial with each coefficient in `[lo, hi]`, biased toward the extremes.
fn rpoly(r: &mut Rng, lo: i64, hi: i64) -> Poly {
    let mode = r.below(8);
    let mut p = Poly::ZERO;
    for c in p.0.iter_mut() {
        *c = match (mode, r.below(8)) {
            (0, _) => hi as i32,
            (1, _) => lo as i32,
            (2, k) if k < 4 => {
                if r.below(2) == 0 { hi as i32 } else { lo as i32 }
            }
            (3, k) if k < 2 => r.range(hi - 3.min(hi - lo), hi),
            (3, k) if k < 4 => r.range(lo, lo + 3.min(hi - lo)),
            _ => r.range(lo, hi),
        };
    }
    p
}

#[test]
fn fuzz_ntt_family() {
    let mut r = Rng(1);
    let q1 = (Q - 1) as i64;
    for b in backends() {
        for _ in 0..iters() {
            let p = rpoly(&mut r, -q1, q1);
            let (mut s, mut v) = (p, p);
            scalar::ntt(&mut s);
            unsafe { (b.ntt)(&mut v) };
            assert_eq!(s, v, "{} ntt", b.name);
            assert!(s.0.iter().all(|&x| x.abs() <= 4_268_023));

            let (mut s, mut v) = (p, p);
            scalar::inv_ntt_tomont(&mut s);
            unsafe { (b.inv_tomont)(&mut v) };
            assert_eq!(s, v, "{} inv_tomont", b.name);
            assert!(s.0.iter().all(|&x| x.abs() < Q));

            let (mut s, mut v) = (p, p);
            scalar::inv_ntt_std(&mut s);
            unsafe { (b.inv_std)(&mut v) };
            assert_eq!(s, v, "{} inv_std", b.name);
            assert!(s.0.iter().all(|&x| x.abs() < Q));
        }
    }
}

#[test]
fn fuzz_pointwise() {
    let mut r = Rng(2);
    let q1 = (Q - 1) as i64;
    for b in backends() {
        for _ in 0..iters() {
            let x = rpoly(&mut r, -q1, q1);
            let y = rpoly(&mut r, -q1, q1);
            let (mut s, mut v) = (Poly::ZERO, Poly::ZERO);
            scalar::pointwise_mul(&x, &y, &mut s);
            unsafe { (b.pmul)(&x, &y, &mut v) };
            assert_eq!(s, v, "{} pmul", b.name);

            let n = r.below(9) as usize;
            let row: Vec<Poly> = (0..n).map(|_| rpoly(&mut r, -q1, q1)).collect();
            let vec: Vec<Poly> = (0..n).map(|_| rpoly(&mut r, -q1, q1)).collect();
            let (mut s, mut v) = (Poly([7; 256]), Poly([9; 256]));
            scalar::pointwise_mul_acc(&row, &vec, &mut s);
            unsafe { (b.pacc)(&row, &vec, &mut v) };
            assert_eq!(s, v, "{} pacc n={n}", b.name);

            let n = r.below(8) as usize;
            let (mut s, mut v) = (Poly([7; 256]), Poly([9; 256]));
            scalar::pointwise_mul_acc_sub(&row[..n.min(row.len())], &vec[..n.min(row.len())], &x, &y, &mut s);
            unsafe { (b.pacc_sub)(&row[..n.min(row.len())], &vec[..n.min(row.len())], &x, &y, &mut v) };
            assert_eq!(s, v, "{} pacc_sub n={n}", b.name);
        }
    }
}

#[test]
fn fuzz_elementwise() {
    let mut r = Rng(3);
    let q1 = (Q - 1) as i64;
    for b in backends() {
        for _ in 0..iters() {
            let x = rpoly(&mut r, i32::MIN as i64, i32::MAX as i64);
            let y = rpoly(&mut r, i32::MIN as i64, i32::MAX as i64);
            let (mut s, mut v) = (Poly::ZERO, Poly::ZERO);
            scalar::poly_add(&x, &y, &mut s);
            unsafe { (b.add)(&x, &y, &mut v) };
            assert_eq!(s, v, "{} add", b.name);
            scalar::poly_sub(&x, &y, &mut s);
            unsafe { (b.sub)(&x, &y, &mut v) };
            assert_eq!(s, v, "{} sub", b.name);

            let lim = (1i64 << 31) - (1i64 << 22) - 1;
            let p = rpoly(&mut r, -lim, lim);
            let (mut s, mut v) = (p, p);
            scalar::reduce32_poly(&mut s);
            unsafe { (b.reduce32)(&mut v) };
            assert_eq!(s, v, "{} reduce32", b.name);
            for i in 0..256 {
                assert!(s.0[i].abs() < Q, "reduce32 out of range for {}", p.0[i]);
                assert_eq!((s.0[i] as i64 - p.0[i] as i64).rem_euclid(Q as i64), 0);
            }

            let p = rpoly(&mut r, -q1, q1);
            let (mut s, mut v) = (p, p);
            scalar::caddq_poly(&mut s);
            unsafe { (b.caddq)(&mut v) };
            assert_eq!(s, v, "{} caddq", b.name);

            let p = rpoly(&mut r, 0, q1);
            let (mut s1, mut s0, mut v1, mut v0) = (Poly::ZERO, Poly::ZERO, Poly::ZERO, Poly::ZERO);
            scalar::power2round(&p, &mut s1, &mut s0);
            unsafe { (b.p2r)(&p, &mut v1, &mut v0) };
            assert_eq!((s1, s0), (v1, v0), "{} p2r", b.name);
            scalar::decompose_32(&p, &mut s1, &mut s0);
            unsafe { (b.dec32)(&p, &mut v1, &mut v0) };
            assert_eq!((s1, s0), (v1, v0), "{} dec32", b.name);
            scalar::decompose_88(&p, &mut s1, &mut s0);
            unsafe { (b.dec88)(&p, &mut v1, &mut v0) };
            assert_eq!((s1, s0), (v1, v0), "{} dec88", b.name);
        }
    }
}

#[test]
fn fuzz_hints_and_norm() {
    let mut r = Rng(4);
    let q1 = (Q - 1) as i64;
    for b in backends() {
        for _ in 0..iters() {
            for (g2, m, is32) in [(GAMMA2_32, 16i64, true), (GAMMA2_88, 44i64, false)] {
                let density = r.below(6);
                let mut a0 = Poly::ZERO;
                let mut a1 = Poly::ZERO;
                for i in 0..256 {
                    a0.0[i] = match r.below(8 + 8 * density) {
                        0 => g2,
                        1 => -g2,
                        2 => g2 + 1,
                        3 => -g2 - 1,
                        4 => g2 - 1,
                        5 => -g2 + 1,
                        6 => r.range(-2 * g2 as i64, 2 * g2 as i64),
                        7 => r.range(i32::MIN as i64, i32::MAX as i64),
                        _ => r.range(-(g2 as i64) + 1, g2 as i64),
                    };
                    a1.0[i] = match r.below(6) {
                        0 => 0,
                        1 => -(r.below(50) as i32),
                        _ => r.below(m as u64) as i32,
                    };
                }
                let cap = r.below(81) as usize;
                let written = r.below(cap as u64 + 1) as usize;
                let mut hs = std::vec![0xEEu8; cap];
                let mut hv = std::vec![0xEEu8; cap];
                let (cs, cv) = if is32 {
                    (scalar::make_hint_32(&a0, &a1, &mut hs, written), unsafe { (b.mh32)(&a0, &a1, &mut hv, written) })
                } else {
                    (scalar::make_hint_88(&a0, &a1, &mut hs, written), unsafe { (b.mh88)(&a0, &a1, &mut hv, written) })
                };
                assert_eq!(cs, cv, "{} make_hint count", b.name);
                assert_eq!(hs, hv, "{} make_hint buf", b.name);

                // use_hint with a random strictly increasing index set.
                let p = rpoly(&mut r, 0, q1);
                let dens = r.below(5);
                let mut idx = Vec::new();
                for i in 0..256u32 {
                    let take = match dens {
                        0 => false,
                        1 => r.below(64) == 0,
                        2 => r.below(8) == 0,
                        3 => r.below(2) == 0,
                        _ => true,
                    };
                    if take {
                        idx.push(i as u8);
                    }
                }
                let (mut s, mut v) = (Poly([-5; 256]), Poly([-7; 256]));
                if is32 {
                    scalar::use_hint_32(&p, &idx, &mut s);
                    unsafe { (b.uh32)(&p, &idx, &mut v) };
                } else {
                    scalar::use_hint_88(&p, &idx, &mut s);
                    unsafe { (b.uh88)(&p, &idx, &mut v) };
                }
                assert_eq!(s, v, "{} use_hint", b.name);
            }

            let bound = match r.below(4) {
                0 => (1 << 17) - 78,
                1 => (1 << 19) - 196,
                2 => GAMMA2_32 - 196,
                _ => r.range(1, (1 << 30) - 1),
            };
            let mut p = match r.below(3) {
                0 => rpoly(&mut r, -(bound as i64 - 1), bound as i64 - 1),
                1 => rpoly(&mut r, -(bound as i64), bound as i64),
                _ => rpoly(&mut r, i32::MIN as i64, i32::MAX as i64),
            };
            if r.below(2) == 0 {
                let pos = r.below(256) as usize;
                p.0[pos] = match r.below(6) {
                    0 => bound,
                    1 => -bound,
                    2 => bound - 1,
                    3 => -(bound - 1),
                    4 => i32::MIN,
                    _ => i32::MAX,
                };
            }
            let want = p.0.iter().any(|&x| (x as i64).abs() >= bound as i64);
            assert_eq!(scalar::chknorm(&p, bound), want, "scalar chknorm");
            assert_eq!(unsafe { (b.chknorm)(&p, bound) }, want, "{} chknorm", b.name);
        }
    }
}

#[test]
fn fuzz_rejection_samplers() {
    let mut r = Rng(5);
    for b in backends() {
        for it in 0..iters() * 4 {
            let len = match r.below(6) {
                0 => r.below(64) as usize,
                1 => 136,
                2 => 168,
                3 => 272,
                4 => 840,
                _ => r.below(841) as usize,
            };
            let mut buf = std::vec![0u8; len];
            r.fill(&mut buf);
            match r.below(5) {
                0 => {
                    // Heavy rejection: most candidates >= Q / most nibbles == 15.
                    for x in buf.iter_mut() {
                        if r.below(4) != 0 {
                            *x = 0xFF;
                        }
                    }
                }
                1 => {
                    for x in buf.iter_mut() {
                        if r.below(2) == 0 {
                            *x |= 0xF0;
                        }
                    }
                }
                2 => {
                    // Values right at the Q boundary: Q-1, Q, Q+1 (3-byte LE, with random top bit).
                    for c in buf.chunks_exact_mut(3) {
                        let v = (Q as u32).wrapping_add(r.below(3) as u32).wrapping_sub(1);
                        c[0] = v as u8;
                        c[1] = (v >> 8) as u8;
                        c[2] = (v >> 16) as u8 | ((r.below(2) as u8) << 7);
                    }
                }
                _ => {}
            }
            let init = match r.below(5) {
                0 => 0,
                1 => 256,
                2 => 255 - r.below(20) as usize,
                _ => r.below(257) as usize,
            };
            let sentinel = 0x1234_5678 + it as i32;
            for (name, sf, vf) in [
                ("rej_uniform", scalar::rej_uniform as fn(&mut [i32; 256], usize, &[u8]) -> usize, b.rej_u),
                ("rej_eta2", scalar::rej_eta2, b.rej_e2),
                ("rej_eta4", scalar::rej_eta4, b.rej_e4),
            ] {
                let mut so = [sentinel; 256];
                let mut vo = [sentinel; 256];
                let cs = sf(&mut so, init, &buf);
                let cv = unsafe { vf(&mut vo, init, &buf) };
                assert_eq!(cs, cv, "{} {name} count init={init} len={len}", b.name);
                assert_eq!(so, vo, "{} {name} out init={init} len={len}", b.name);
                assert!(cs <= 256);
            }
        }
    }
}

#[test]
fn fuzz_packing() {
    let mut r = Rng(6);
    for b in backends() {
        for _ in 0..iters() {
            let p = rpoly(&mut r, -(1 << 17) + 1, 1 << 17);
            let (mut s, mut v) = ([0u8; 576], [0xAAu8; 576]);
            packing::pack_z18_scalar(&p, &mut s);
            unsafe { (b.pack_z18)(&p, &mut v) };
            assert_eq!(s, v, "{} pack_z18", b.name);
            let mut raw = [0u8; 576];
            r.fill(&mut raw);
            let (mut ps, mut pv) = (Poly::ZERO, Poly([1; 256]));
            packing::unpack_z18_scalar(&raw, &mut ps);
            unsafe { (b.unpack_z18)(&raw, &mut pv) };
            assert_eq!(ps, pv, "{} unpack_z18", b.name);

            let p = rpoly(&mut r, -(1 << 19) + 1, 1 << 19);
            let (mut s, mut v) = ([0u8; 640], [0xAAu8; 640]);
            packing::pack_z20_scalar(&p, &mut s);
            unsafe { (b.pack_z20)(&p, &mut v) };
            assert_eq!(s, v, "{} pack_z20", b.name);
            let mut raw = [0u8; 640];
            r.fill(&mut raw);
            packing::unpack_z20_scalar(&raw, &mut ps);
            unsafe { (b.unpack_z20)(&raw, &mut pv) };
            assert_eq!(ps, pv, "{} unpack_z20", b.name);

            let p = rpoly(&mut r, 0, 15);
            let (mut s, mut v) = ([0u8; 128], [0xAAu8; 128]);
            packing::pack_w1_4_scalar(&p, &mut s);
            unsafe { (b.pack_w1_4)(&p, &mut v) };
            assert_eq!(s, v, "{} pack_w1_4", b.name);

            let p = rpoly(&mut r, 0, 43);
            let (mut s, mut v) = ([0u8; 192], [0xAAu8; 192]);
            packing::pack_w1_6_scalar(&p, &mut s);
            unsafe { (b.pack_w1_6)(&p, &mut v) };
            assert_eq!(s, v, "{} pack_w1_6", b.name);

            let mut raw = [0u8; 320];
            r.fill(&mut raw);
            packing::unpack_t1_shiftl13_scalar(&raw, &mut ps);
            unsafe { (b.unpack_t1)(&raw, &mut pv) };
            assert_eq!(ps, pv, "{} unpack_t1", b.name);
            assert!(ps.0.iter().all(|&x| x >= 0 && x < Q));
        }
    }
}

#[test]
fn fuzz_keccak_batched() {
    use keccak::{SHAKE128_RATE, SHAKE256_RATE};
    if !has_avx2() {
        return;
    }
    let mut r = Rng(7);
    for _ in 0..iters() / 4 + 1 {
        let mut rho = [0u8; 32];
        r.fill(&mut rho);
        let mut rhop = [0u8; 64];
        r.fill(&mut rhop);
        let mut sr = [(0u8, 0u8); 8];
        let mut nonces = [0u16; 8];
        for l in 0..8 {
            sr[l] = (r.next() as u8, r.next() as u8);
            nonces[l] = r.next() as u16;
        }
        let active = r.below(9) as usize;

        let mut o8 = [[0x5Au8; 5 * SHAKE128_RATE]; 8];
        if has_avx512() { unsafe { keccak::avx512::shake128_34_x8_5blk(&rho, &sr, &mut o8, active) } } else { keccak::shake128_34_x8_5blk(&rho, &sr, &mut o8, active) };
        let mut o4 = [[0x5Au8; 5 * SHAKE128_RATE]; 8];
        let a4 = active.min(4);
        let sr4 = [sr[0], sr[1], sr[2], sr[3]];
        unsafe { keccak::avx2::shake128_34_x4_5blk(&rho, &sr4, &mut o4[..a4], a4) };
        for l in 0..8 {
            let mut want = [0x5Au8; 5 * SHAKE128_RATE];
            if l < active {
                let _ = keccak::scalar::shake128_34_squeeze_blocks::<5>(&rho, sr[l].0, sr[l].1, &mut want);
            }
            assert_eq!(o8[l], want, "x8 shake128 lane {l} active {active}");
            if l < 4 {
                let mut want4 = [0x5Au8; 5 * SHAKE128_RATE];
                if l < a4 {
                    want4 = want;
                }
                assert_eq!(o4[l], want4, "x4 shake128 lane {l} active {a4}");
            }
        }

        macro_rules! s256 {
            ($blocks:expr) => {{
                const B: usize = $blocks;
                const L: usize = B * SHAKE256_RATE;
                let mut o8 = [[0x5Au8; L]; 8];
                if has_avx512() { unsafe { keccak::avx512::shake256_66_x8_blocks::<B, L>(&rhop, &nonces, &mut o8[..active], active) } } else { keccak::shake256_66_x8_blocks::<B, L>(&rhop, &nonces, &mut o8[..active], active) };
                let mut o4 = [[0x5Au8; L]; 4];
                let n4 = [nonces[0], nonces[1], nonces[2], nonces[3]];
                unsafe { keccak::avx2::shake256_66_x4_blocks::<B, L>(&rhop, &n4, &mut o4[..a4], a4) };
                for l in 0..8 {
                    let mut want = [0x5Au8; L];
                    let mut want2 = [0x5Au8; L];
                    if l < active {
                        let _ = keccak::scalar::shake256_66_squeeze_blocks::<B>(&rhop, nonces[l], &mut want);
                        keccak::scalar::shake256_66_squeeze_only::<B>(&rhop, nonces[l], &mut want2);
                        assert_eq!(want, want2, "squeeze_only vs squeeze_blocks");
                    }
                    assert_eq!(o8[l], want, "x8 shake256 lane {l} active {active}");
                    if l < a4 {
                        assert_eq!(o4[l], want, "x4 shake256 lane {l}");
                    } else if l < 4 {
                        assert!(o4[l].iter().all(|&x| x == 0x5A));
                    }
                }
            }};
        }
        s256!(1);
        s256!(2);
        s256!(5);
    }
}

#[test]
fn fuzz_sponge_chunking() {
    use shake::{
        Shake128, Shake256,
        digest::{ExtendableOutput, Update, XofReader},
    };
    let mut r = Rng(8);
    for _ in 0..iters() {
        let total = r.below(900) as usize;
        let mut data = std::vec![0u8; total];
        r.fill(&mut data);
        let out_len = r.below(900) as usize;

        let mut ref256 = Shake256::default();
        ref256.update(&data);
        let mut want256 = std::vec![0u8; out_len];
        ref256.finalize_xof().read(&mut want256);
        let mut ref128 = Shake128::default();
        ref128.update(&data);
        let mut want128 = std::vec![0u8; out_len];
        ref128.finalize_xof().read(&mut want128);

        let mut s256 = keccak::Shake256State::new();
        let mut s128 = keccak::Shake128State::new();
        let mut off = 0;
        while off < total {
            let n = match r.below(4) {
                0 => 0,
                1 => r.below(9) as usize,
                2 => r.below(200) as usize,
                _ => r.below(600) as usize,
            }
            .min(total - off);
            s256.absorb(&data[off..off + n]);
            s128.absorb(&data[off..off + n]);
            off += n;
        }
        s256.finalize();
        s128.finalize();
        let mut got256 = std::vec![0u8; out_len];
        let mut got128 = std::vec![0u8; out_len];
        let mut off = 0;
        while off < out_len {
            let n = match r.below(4) {
                0 => 0,
                1 => r.below(9) as usize,
                2 => r.below(200) as usize,
                _ => r.below(600) as usize,
            }
            .min(out_len - off);
            s256.squeeze(&mut got256[off..off + n]);
            s128.squeeze(&mut got128[off..off + n]);
            off += n;
        }
        assert_eq!(got256, want256, "SHAKE256 chunked total={total} out={out_len}");
        assert_eq!(got128, want128, "SHAKE128 chunked total={total} out={out_len}");
    }
}
