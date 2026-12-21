//! aarch64 NEON 2-way batched Keccak-f[1600] (`SHAKE128` / `SHAKE256`).

#![allow(clippy::undocumented_unsafe_blocks)]

use core::arch::aarch64::*;

use crate::keccak::scalar::{RC, SHAKE128_RATE, SHAKE256_RATE};

#[inline(always)]
unsafe fn rol64<const L: i32, const R: i32>(x: uint64x2_t) -> uint64x2_t {
    unsafe { vorrq_u64(vshlq_n_u64::<L>(x), vshrq_n_u64::<R>(x)) }
}

#[inline(always)]
unsafe fn xor5(
    a: uint64x2_t,
    b: uint64x2_t,
    c: uint64x2_t,
    d: uint64x2_t,
    e: uint64x2_t,
) -> uint64x2_t {
    unsafe { veorq_u64(veorq_u64(veorq_u64(a, b), veorq_u64(c, d)), e) }
}

#[inline(always)]
unsafe fn chi(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
    unsafe { veorq_u64(a, vbicq_u64(c, b)) }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn keccak_f1600_x2(state: &mut [uint64x2_t; 25]) {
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

        for round in 0..24 {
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

            aba = eba;
            abe = ebe;
            abi = ebi;
            abo = ebo;
            abu = ebu;
            aga = ega;
            age = ege;
            agi = egi;
            ago = ego;
            agu = egu;
            aka = eka;
            ake = eke;
            aki = eki;
            ako = eko;
            aku = eku;
            ama = ema;
            ame = eme;
            ami = emi;
            amo = emo;
            amu = emu;
            asa = esa;
            ase = ese;
            asi = esi;
            aso = eso;
            asu = esu;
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

#[target_feature(enable = "neon")]
pub(crate) unsafe fn shake128_34_x2_5blk(
    rho: &[u8; 32],
    sr: &[(u8, u8); 2],
    outs: &mut [[u8; 5 * SHAKE128_RATE]; 2],
    active: usize,
) {
    unsafe {
        let mut st = [vdupq_n_u64(0); 25];
        for i in 0..4 {
            let w = u64::from_le_bytes([
                rho[8 * i],
                rho[8 * i + 1],
                rho[8 * i + 2],
                rho[8 * i + 3],
                rho[8 * i + 4],
                rho[8 * i + 5],
                rho[8 * i + 6],
                rho[8 * i + 7],
            ]);
            st[i] = vdupq_n_u64(w);
        }
        let s4 = [
            (sr[0].0 as u64) | ((sr[0].1 as u64) << 8) | (0x1Fu64 << 16),
            (sr[1].0 as u64) | ((sr[1].1 as u64) << 8) | (0x1Fu64 << 16),
        ];
        st[4] = vld1q_u64(s4.as_ptr());
        st[SHAKE128_RATE / 8 - 1] = vdupq_n_u64(1u64 << 63);

        let mut lane_words = [[0u64; 2]; 21];
        for b in 0..5 {
            keccak_f1600_x2(&mut st);
            for w in 0..21 {
                vst1q_u64(lane_words[w].as_mut_ptr(), st[w]);
            }
            let base = b * SHAKE128_RATE;
            for lane in 0..active {
                let dst = &mut outs[lane][base..base + SHAKE128_RATE];
                for w in 0..21 {
                    dst[8 * w..8 * w + 8].copy_from_slice(&lane_words[w][lane].to_le_bytes());
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn shake256_66_x2_blocks<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    nonces: &[u16; 2],
    outs: &mut [[u8; BUF_LEN]],
    active: usize,
) {
    debug_assert_eq!(BUF_LEN, BLOCKS * SHAKE256_RATE);
    unsafe {
        let mut st = [vdupq_n_u64(0); 25];
        for i in 0..8 {
            let w = u64::from_le_bytes([
                rhop[8 * i],
                rhop[8 * i + 1],
                rhop[8 * i + 2],
                rhop[8 * i + 3],
                rhop[8 * i + 4],
                rhop[8 * i + 5],
                rhop[8 * i + 6],
                rhop[8 * i + 7],
            ]);
            st[i] = vdupq_n_u64(w);
        }
        let s8 = [
            (nonces[0] as u64) | (0x1Fu64 << 16),
            (nonces[1] as u64) | (0x1Fu64 << 16),
        ];
        st[8] = vld1q_u64(s8.as_ptr());
        st[SHAKE256_RATE / 8 - 1] = vdupq_n_u64(1u64 << 63);

        let mut lane_words = [[0u64; 2]; 17];
        for b in 0..BLOCKS {
            keccak_f1600_x2(&mut st);
            for w in 0..17 {
                vst1q_u64(lane_words[w].as_mut_ptr(), st[w]);
            }
            let base = b * SHAKE256_RATE;
            for lane in 0..active {
                let dst = &mut outs[lane][base..base + SHAKE256_RATE];
                for w in 0..17 {
                    dst[8 * w..8 * w + 8].copy_from_slice(&lane_words[w][lane].to_le_bytes());
                }
            }
        }
    }
}
