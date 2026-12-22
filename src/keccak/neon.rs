//! aarch64 NEON 2-way batched Keccak-f\[1600\] (`SHAKE128` / `SHAKE256`).
//!
//! Uses only baseline ARMv8-A NEON intrinsics (safe on all `aarch64` CPUs).

use core::arch::aarch64::*;

use crate::keccak::scalar::{RC, SHAKE128_RATE, SHAKE256_RATE};

#[inline(always)]
unsafe fn rol64<const L: i32, const R: i32>(x: uint64x2_t) -> uint64x2_t {
    // SAFETY: Caller has enabled NEON target feature; L + R == 64.
    unsafe { vsriq_n_u64::<R>(vshlq_n_u64::<L>(x), x) }
}

#[inline(always)]
unsafe fn xor5(
    a: uint64x2_t,
    b: uint64x2_t,
    c: uint64x2_t,
    d: uint64x2_t,
    e: uint64x2_t,
) -> uint64x2_t {
    // SAFETY: Caller has enabled NEON target feature.
    unsafe { veorq_u64(veorq_u64(veorq_u64(a, b), veorq_u64(c, d)), e) }
}

#[inline(always)]
unsafe fn chi(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
    // SAFETY: Caller has enabled NEON target feature. `vbicq_u64(c, b)` computes `c & !b`.
    unsafe { veorq_u64(a, vbicq_u64(c, b)) }
}

/// Write `W` 64-bit little-endian rate words from `active` (0..=2) NEON lanes directly into
/// unaligned byte buffers without an intermediate stack transpose array.
#[inline(always)]
unsafe fn store_lanes<const W: usize, const BUF_LEN: usize>(
    st: &[uint64x2_t; 25],
    outs: &mut [[u8; BUF_LEN]],
    base: usize,
    active: usize,
) {
    // SAFETY: Caller has enabled NEON target feature and verified `active <= 2`,
    // `outs.len() >= active`, and `base + 8 * W <= BUF_LEN`. `write_unaligned` is valid
    // for 1-byte aligned `[u8; BUF_LEN]` buffers on all endiannesses.
    unsafe {
        if active == 2 {
            let d0 = outs[0].as_mut_ptr().add(base);
            let d1 = outs[1].as_mut_ptr().add(base);
            for w in 0..W {
                let v = st[w];
                core::ptr::write_unaligned(
                    d0.add(8 * w).cast::<u64>(),
                    vgetq_lane_u64::<0>(v).to_le(),
                );
                core::ptr::write_unaligned(
                    d1.add(8 * w).cast::<u64>(),
                    vgetq_lane_u64::<1>(v).to_le(),
                );
            }
        } else if active == 1 {
            let d0 = outs[0].as_mut_ptr().add(base);
            for w in 0..W {
                core::ptr::write_unaligned(
                    d0.add(8 * w).cast::<u64>(),
                    vgetq_lane_u64::<0>(st[w]).to_le(),
                );
            }
        }
    }
}

/// 2-way parallel Keccak-f\[1600\] (24 rounds, 2-round unrolled to eliminate state copies).
#[inline(never)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn keccak_f1600_x2(state: &mut [uint64x2_t; 25]) {
    // SAFETY: NEON is enabled; all array indices are constants in 0..25.
    unsafe {
        let mut aba = state[0];
        let mut abe = state[1];
        let mut abi = state[2];
        let mut abo = state[3];
        let mut abu = state[4];
        let mut aga = state[5];
        let mut age = state[6];
        let mut agi = state[7];
        let mut ago = state[8];
        let mut agu = state[9];
        let mut aka = state[10];
        let mut ake = state[11];
        let mut aki = state[12];
        let mut ako = state[13];
        let mut aku = state[14];
        let mut ama = state[15];
        let mut ame = state[16];
        let mut ami = state[17];
        let mut amo = state[18];
        let mut amu = state[19];
        let mut asa = state[20];
        let mut ase = state[21];
        let mut asi = state[22];
        let mut aso = state[23];
        let mut asu = state[24];

        for round in (0..24).step_by(2) {
            // Round 0: a -> e
            let bca = xor5(aba, aga, aka, ama, asa);
            let bce = xor5(abe, age, ake, ame, ase);
            let bci = xor5(abi, agi, aki, ami, asi);
            let bco = xor5(abo, ago, ako, amo, aso);
            let bcu = xor5(abu, agu, aku, amu, asu);

            let da = veorq_u64(bcu, rol64::<1, 63>(bce));
            let de = veorq_u64(bca, rol64::<1, 63>(bci));
            let di = veorq_u64(bce, rol64::<1, 63>(bco));
            let do_ = veorq_u64(bci, rol64::<1, 63>(bcu));
            let du = veorq_u64(bco, rol64::<1, 63>(bca));

            let t0 = veorq_u64(aba, da);
            let t1 = rol64::<44, 20>(veorq_u64(age, de));
            let t2 = rol64::<43, 21>(veorq_u64(aki, di));
            let t3 = rol64::<21, 43>(veorq_u64(amo, do_));
            let t4 = rol64::<14, 50>(veorq_u64(asu, du));
            let eba = veorq_u64(chi(t0, t1, t2), vdupq_n_u64(RC[round]));
            let ebe = chi(t1, t2, t3);
            let ebi = chi(t2, t3, t4);
            let ebo = chi(t3, t4, t0);
            let ebu = chi(t4, t0, t1);

            let t0 = rol64::<28, 36>(veorq_u64(abo, do_));
            let t1 = rol64::<20, 44>(veorq_u64(agu, du));
            let t2 = rol64::<3, 61>(veorq_u64(aka, da));
            let t3 = rol64::<45, 19>(veorq_u64(ame, de));
            let t4 = rol64::<61, 3>(veorq_u64(asi, di));
            let ega = chi(t0, t1, t2);
            let ege = chi(t1, t2, t3);
            let egi = chi(t2, t3, t4);
            let ego = chi(t3, t4, t0);
            let egu = chi(t4, t0, t1);

            let t0 = rol64::<1, 63>(veorq_u64(abe, de));
            let t1 = rol64::<6, 58>(veorq_u64(agi, di));
            let t2 = rol64::<25, 39>(veorq_u64(ako, do_));
            let t3 = rol64::<8, 56>(veorq_u64(amu, du));
            let t4 = rol64::<18, 46>(veorq_u64(asa, da));
            let eka = chi(t0, t1, t2);
            let eke = chi(t1, t2, t3);
            let eki = chi(t2, t3, t4);
            let eko = chi(t3, t4, t0);
            let eku = chi(t4, t0, t1);

            let t0 = rol64::<27, 37>(veorq_u64(abu, du));
            let t1 = rol64::<36, 28>(veorq_u64(aga, da));
            let t2 = rol64::<10, 54>(veorq_u64(ake, de));
            let t3 = rol64::<15, 49>(veorq_u64(ami, di));
            let t4 = rol64::<56, 8>(veorq_u64(aso, do_));
            let ema = chi(t0, t1, t2);
            let eme = chi(t1, t2, t3);
            let emi = chi(t2, t3, t4);
            let emo = chi(t3, t4, t0);
            let emu = chi(t4, t0, t1);

            let t0 = rol64::<62, 2>(veorq_u64(abi, di));
            let t1 = rol64::<55, 9>(veorq_u64(ago, do_));
            let t2 = rol64::<39, 25>(veorq_u64(aku, du));
            let t3 = rol64::<41, 23>(veorq_u64(ama, da));
            let t4 = rol64::<2, 62>(veorq_u64(ase, de));
            let esa = chi(t0, t1, t2);
            let ese = chi(t1, t2, t3);
            let esi = chi(t2, t3, t4);
            let eso = chi(t3, t4, t0);
            let esu = chi(t4, t0, t1);

            // Round 1: e -> a
            let bca = xor5(eba, ega, eka, ema, esa);
            let bce = xor5(ebe, ege, eke, eme, ese);
            let bci = xor5(ebi, egi, eki, emi, esi);
            let bco = xor5(ebo, ego, eko, emo, eso);
            let bcu = xor5(ebu, egu, eku, emu, esu);

            let da = veorq_u64(bcu, rol64::<1, 63>(bce));
            let de = veorq_u64(bca, rol64::<1, 63>(bci));
            let di = veorq_u64(bce, rol64::<1, 63>(bco));
            let do_ = veorq_u64(bci, rol64::<1, 63>(bcu));
            let du = veorq_u64(bco, rol64::<1, 63>(bca));

            let t0 = veorq_u64(eba, da);
            let t1 = rol64::<44, 20>(veorq_u64(ege, de));
            let t2 = rol64::<43, 21>(veorq_u64(eki, di));
            let t3 = rol64::<21, 43>(veorq_u64(emo, do_));
            let t4 = rol64::<14, 50>(veorq_u64(esu, du));
            aba = veorq_u64(chi(t0, t1, t2), vdupq_n_u64(RC[round + 1]));
            abe = chi(t1, t2, t3);
            abi = chi(t2, t3, t4);
            abo = chi(t3, t4, t0);
            abu = chi(t4, t0, t1);

            let t0 = rol64::<28, 36>(veorq_u64(ebo, do_));
            let t1 = rol64::<20, 44>(veorq_u64(egu, du));
            let t2 = rol64::<3, 61>(veorq_u64(eka, da));
            let t3 = rol64::<45, 19>(veorq_u64(eme, de));
            let t4 = rol64::<61, 3>(veorq_u64(esi, di));
            aga = chi(t0, t1, t2);
            age = chi(t1, t2, t3);
            agi = chi(t2, t3, t4);
            ago = chi(t3, t4, t0);
            agu = chi(t4, t0, t1);

            let t0 = rol64::<1, 63>(veorq_u64(ebe, de));
            let t1 = rol64::<6, 58>(veorq_u64(egi, di));
            let t2 = rol64::<25, 39>(veorq_u64(eko, do_));
            let t3 = rol64::<8, 56>(veorq_u64(emu, du));
            let t4 = rol64::<18, 46>(veorq_u64(esa, da));
            aka = chi(t0, t1, t2);
            ake = chi(t1, t2, t3);
            aki = chi(t2, t3, t4);
            ako = chi(t3, t4, t0);
            aku = chi(t4, t0, t1);

            let t0 = rol64::<27, 37>(veorq_u64(ebu, du));
            let t1 = rol64::<36, 28>(veorq_u64(ega, da));
            let t2 = rol64::<10, 54>(veorq_u64(eke, de));
            let t3 = rol64::<15, 49>(veorq_u64(emi, di));
            let t4 = rol64::<56, 8>(veorq_u64(eso, do_));
            ama = chi(t0, t1, t2);
            ame = chi(t1, t2, t3);
            ami = chi(t2, t3, t4);
            amo = chi(t3, t4, t0);
            amu = chi(t4, t0, t1);

            let t0 = rol64::<62, 2>(veorq_u64(ebi, di));
            let t1 = rol64::<55, 9>(veorq_u64(ego, do_));
            let t2 = rol64::<39, 25>(veorq_u64(eku, du));
            let t3 = rol64::<41, 23>(veorq_u64(ema, da));
            let t4 = rol64::<2, 62>(veorq_u64(ese, de));
            asa = chi(t0, t1, t2);
            ase = chi(t1, t2, t3);
            asi = chi(t2, t3, t4);
            aso = chi(t3, t4, t0);
            asu = chi(t4, t0, t1);
        }

        state[0] = aba;
        state[1] = abe;
        state[2] = abi;
        state[3] = abo;
        state[4] = abu;
        state[5] = aga;
        state[6] = age;
        state[7] = agi;
        state[8] = ago;
        state[9] = agu;
        state[10] = aka;
        state[11] = ake;
        state[12] = aki;
        state[13] = ako;
        state[14] = aku;
        state[15] = ama;
        state[16] = ame;
        state[17] = ami;
        state[18] = amo;
        state[19] = amu;
        state[20] = asa;
        state[21] = ase;
        state[22] = asi;
        state[23] = aso;
        state[24] = asu;
    }
}

/// # Safety
/// - Caller must ensure `outs.len() >= active` and `active <= 2`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn shake128_34_x2_5blk(
    rho: &[u8; 32],
    sr: &[(u8, u8); 2],
    outs: &mut [[u8; 5 * SHAKE128_RATE]],
    active: usize,
) {
    assert!(active <= 2 && outs.len() >= active);
    // SAFETY: NEON is enabled; active <= 2 <= outs.len() and 5 * SHAKE128_RATE == 5 * 21 * 8.
    unsafe {
        let mut st = [vdupq_n_u64(0); 25];
        for i in 0..4 {
            let w = u64::from_le_bytes(rho[8 * i..8 * i + 8].try_into().unwrap());
            st[i] = vdupq_n_u64(w);
        }
        let s4_0 = (sr[0].0 as u64) | ((sr[0].1 as u64) << 8) | (0x1Fu64 << 16);
        let s4_1 = (sr[1].0 as u64) | ((sr[1].1 as u64) << 8) | (0x1Fu64 << 16);
        st[4] = vsetq_lane_u64::<1>(s4_1, vdupq_n_u64(s4_0));
        st[SHAKE128_RATE / 8 - 1] = vdupq_n_u64(1u64 << 63);

        for b in 0..5 {
            keccak_f1600_x2(&mut st);
            store_lanes::<21, { 5 * SHAKE128_RATE }>(&st, outs, b * SHAKE128_RATE, active);
        }
    }
}

/// # Safety
/// - Caller must ensure `outs.len() >= active`, `active <= 2`, and `BUF_LEN == BLOCKS * SHAKE256_RATE`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn shake256_66_x2_blocks<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    nonces: &[u16; 2],
    outs: &mut [[u8; BUF_LEN]],
    active: usize,
) {
    assert!(active <= 2 && outs.len() >= active && BUF_LEN == BLOCKS * SHAKE256_RATE);
    // SAFETY: NEON is enabled; active <= 2 <= outs.len() and BUF_LEN == BLOCKS * 17 * 8.
    unsafe {
        let mut st = [vdupq_n_u64(0); 25];
        for i in 0..8 {
            let w = u64::from_le_bytes(rhop[8 * i..8 * i + 8].try_into().unwrap());
            st[i] = vdupq_n_u64(w);
        }
        #[cfg_attr(not(feature = "zeroize"), allow(unused_mut))]
        let mut s8_0 = (nonces[0] as u64) | (0x1Fu64 << 16);
        #[cfg_attr(not(feature = "zeroize"), allow(unused_mut))]
        let mut s8_1 = (nonces[1] as u64) | (0x1Fu64 << 16);
        st[8] = vsetq_lane_u64::<1>(s8_1, vdupq_n_u64(s8_0));
        st[SHAKE256_RATE / 8 - 1] = vdupq_n_u64(1u64 << 63);

        for b in 0..BLOCKS {
            keccak_f1600_x2(&mut st);
            store_lanes::<17, BUF_LEN>(&st, outs, b * SHAKE256_RATE, active);
        }

        #[cfg(feature = "zeroize")]
        {
            use zeroize::Zeroize;
            let z = vdupq_n_u64(0);
            for w in &mut st {
                core::ptr::write_volatile(w, z);
            }
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
            // Overwrite any spilled NEON slots inside `keccak_f1600_x2`'s frame.
            keccak_f1600_x2(core::hint::black_box(&mut st));
            for w in &mut st {
                core::ptr::write_volatile(w, z);
            }
            s8_0.zeroize();
            s8_1.zeroize();
            core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
        }
        let _ = (s8_0, s8_1);
    }
}
