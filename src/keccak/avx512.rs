//! x86_64 AVX-512 8-way batched Keccak-f[1600] (`SHAKE128` / `SHAKE256`).
//!
//! Exploits `vpternlogq` (`0x96` for 3-way XOR, `0xD2` for Chi `a ^ (~b & c)`)
//! and single-instruction `vprolq` (`_mm512_rol_epi64`), keeping all 25 lanes
//! resident in ZMM registers across all 24 rounds.

#![allow(clippy::undocumented_unsafe_blocks)]

use core::arch::x86_64::*;

use crate::keccak::scalar::{RC, SHAKE128_RATE, SHAKE256_RATE};

#[inline(always)]
unsafe fn xor3(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    unsafe { _mm512_ternarylogic_epi64::<0x96>(a, b, c) }
}

#[inline(always)]
unsafe fn xor5(a: __m512i, b: __m512i, c: __m512i, d: __m512i, e: __m512i) -> __m512i {
    unsafe { xor3(xor3(a, b, c), d, e) }
}

/// `a ^ (~b & c)` in a single `vpternlogq` (`0xD2`).
#[inline(always)]
unsafe fn chi(a: __m512i, b: __m512i, c: __m512i) -> __m512i {
    unsafe { _mm512_ternarylogic_epi64::<0xD2>(a, b, c) }
}

/// 8-way parallel Keccak-f[1600] permutation on 8 independent 25-lane states.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn keccak_f1600_x8(state: &mut [__m512i; 25]) {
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

        for &rc in &RC {
            let bca = xor5(aba, aga, aka, ama, asa);
            let bce = xor5(abe, age, ake, ame, ase);
            let bci = xor5(abi, agi, aki, ami, asi);
            let bco = xor5(abo, ago, ako, amo, aso);
            let bcu = xor5(abu, agu, aku, amu, asu);

            let da = _mm512_xor_si512(bcu, _mm512_rol_epi64::<1>(bce));
            let de = _mm512_xor_si512(bca, _mm512_rol_epi64::<1>(bci));
            let di = _mm512_xor_si512(bce, _mm512_rol_epi64::<1>(bco));
            let do_ = _mm512_xor_si512(bci, _mm512_rol_epi64::<1>(bcu));
            let du = _mm512_xor_si512(bco, _mm512_rol_epi64::<1>(bca));

            let t0 = _mm512_xor_si512(aba, da);
            let t1 = _mm512_rol_epi64::<44>(_mm512_xor_si512(age, de));
            let t2 = _mm512_rol_epi64::<43>(_mm512_xor_si512(aki, di));
            let t3 = _mm512_rol_epi64::<21>(_mm512_xor_si512(amo, do_));
            let t4 = _mm512_rol_epi64::<14>(_mm512_xor_si512(asu, du));
            let eba = _mm512_xor_si512(chi(t0, t1, t2), _mm512_set1_epi64(rc as i64));
            let ebe = chi(t1, t2, t3);
            let ebi = chi(t2, t3, t4);
            let ebo = chi(t3, t4, t0);
            let ebu = chi(t4, t0, t1);

            let t0 = _mm512_rol_epi64::<28>(_mm512_xor_si512(abo, do_));
            let t1 = _mm512_rol_epi64::<20>(_mm512_xor_si512(agu, du));
            let t2 = _mm512_rol_epi64::<3>(_mm512_xor_si512(aka, da));
            let t3 = _mm512_rol_epi64::<45>(_mm512_xor_si512(ame, de));
            let t4 = _mm512_rol_epi64::<61>(_mm512_xor_si512(asi, di));
            let ega = chi(t0, t1, t2);
            let ege = chi(t1, t2, t3);
            let egi = chi(t2, t3, t4);
            let ego = chi(t3, t4, t0);
            let egu = chi(t4, t0, t1);

            let t0 = _mm512_rol_epi64::<1>(_mm512_xor_si512(abe, de));
            let t1 = _mm512_rol_epi64::<6>(_mm512_xor_si512(agi, di));
            let t2 = _mm512_rol_epi64::<25>(_mm512_xor_si512(ako, do_));
            let t3 = _mm512_rol_epi64::<8>(_mm512_xor_si512(amu, du));
            let t4 = _mm512_rol_epi64::<18>(_mm512_xor_si512(asa, da));
            let eka = chi(t0, t1, t2);
            let eke = chi(t1, t2, t3);
            let eki = chi(t2, t3, t4);
            let eko = chi(t3, t4, t0);
            let eku = chi(t4, t0, t1);

            let t0 = _mm512_rol_epi64::<27>(_mm512_xor_si512(abu, du));
            let t1 = _mm512_rol_epi64::<36>(_mm512_xor_si512(aga, da));
            let t2 = _mm512_rol_epi64::<10>(_mm512_xor_si512(ake, de));
            let t3 = _mm512_rol_epi64::<15>(_mm512_xor_si512(ami, di));
            let t4 = _mm512_rol_epi64::<56>(_mm512_xor_si512(aso, do_));
            let ema = chi(t0, t1, t2);
            let eme = chi(t1, t2, t3);
            let emi = chi(t2, t3, t4);
            let emo = chi(t3, t4, t0);
            let emu = chi(t4, t0, t1);

            let t0 = _mm512_rol_epi64::<62>(_mm512_xor_si512(abi, di));
            let t1 = _mm512_rol_epi64::<55>(_mm512_xor_si512(ago, do_));
            let t2 = _mm512_rol_epi64::<39>(_mm512_xor_si512(aku, du));
            let t3 = _mm512_rol_epi64::<41>(_mm512_xor_si512(ama, da));
            let t4 = _mm512_rol_epi64::<2>(_mm512_xor_si512(ase, de));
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

/// Absorb 8 × 34-byte SHAKE128 seeds (`rho || s || r`) and squeeze 5 blocks (840 B) per lane.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn shake128_34_x8_5blk(
    rho: &[u8; 32],
    sr: &[(u8, u8); 8],
    outs: &mut [[u8; 5 * SHAKE128_RATE]; 8],
    active: usize,
) {
    unsafe {
        let mut st = [_mm512_setzero_si512(); 25];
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
            st[i] = _mm512_set1_epi64(w as i64);
        }
        let mut s4 = [0u64; 8];
        for l in 0..8 {
            s4[l] = (sr[l].0 as u64) | ((sr[l].1 as u64) << 8) | (0x1Fu64 << 16);
        }
        st[4] = _mm512_loadu_si512(s4.as_ptr().cast());
        st[SHAKE128_RATE / 8 - 1] = _mm512_set1_epi64((1u64 << 63) as i64);

        let mut lane_words = [[0u64; 8]; 21];
        for b in 0..5 {
            keccak_f1600_x8(&mut st);
            for w in 0..21 {
                _mm512_storeu_si512(lane_words[w].as_mut_ptr().cast(), st[w]);
            }
            let base = b * SHAKE128_RATE;
            for lane in 0..active {
                let dst = outs[lane][base..base + SHAKE128_RATE].as_mut_ptr();
                for w in 0..21 {
                    dst.add(8 * w)
                        .cast::<u64>()
                        .write_unaligned(lane_words[w][lane].to_le());
                }
            }
        }
    }
}

/// Absorb 8 × 66-byte SHAKE256 seeds (`rhop || nonce_le`) and squeeze `BLOCKS` blocks per lane.
#[target_feature(enable = "avx512f,avx512vl,avx512dq,avx512bw")]
pub(crate) unsafe fn shake256_66_x8_blocks<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    nonces: &[u16; 8],
    outs: &mut [[u8; BUF_LEN]],
    active: usize,
) {
    debug_assert_eq!(BUF_LEN, BLOCKS * SHAKE256_RATE);
    unsafe {
        let mut st = [_mm512_setzero_si512(); 25];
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
            st[i] = _mm512_set1_epi64(w as i64);
        }
        let mut s8 = [0u64; 8];
        for l in 0..8 {
            s8[l] = (nonces[l] as u64) | (0x1Fu64 << 16);
        }
        st[8] = _mm512_loadu_si512(s8.as_ptr().cast());
        st[SHAKE256_RATE / 8 - 1] = _mm512_set1_epi64((1u64 << 63) as i64);

        let mut lane_words = [[0u64; 8]; 17];
        for b in 0..BLOCKS {
            keccak_f1600_x8(&mut st);
            for w in 0..17 {
                _mm512_storeu_si512(lane_words[w].as_mut_ptr().cast(), st[w]);
            }
            let base = b * SHAKE256_RATE;
            for lane in 0..active {
                let dst = outs[lane][base..base + SHAKE256_RATE].as_mut_ptr();
                for w in 0..17 {
                    dst.add(8 * w)
                        .cast::<u64>()
                        .write_unaligned(lane_words[w][lane].to_le());
                }
            }
        }
    }
}
