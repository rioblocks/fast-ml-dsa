//! x86_64 AVX2 4-way batched Keccak-f[1600] (`SHAKE128` / `SHAKE256`).

#![allow(clippy::undocumented_unsafe_blocks)]

use core::arch::x86_64::*;

use crate::keccak::scalar::{RC, SHAKE128_RATE, SHAKE256_RATE};

#[inline(always)]
unsafe fn rol64<const L: i32, const R: i32>(x: __m256i) -> __m256i {
    unsafe {
        let l = _mm256_slli_epi64::<L>(x);
        let r = _mm256_srli_epi64::<R>(x);
        _mm256_or_si256(l, r)
    }
}

#[inline(always)]
unsafe fn xor5(a: __m256i, b: __m256i, c: __m256i, d: __m256i, e: __m256i) -> __m256i {
    unsafe {
        _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d)),
            e,
        )
    }
}

/// 4-way parallel Keccak-f[1600] permutation on 4 independent 25-lane states transposed
/// into `[__m256i; 25]`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn keccak_f1600_x4(state: &mut [__m256i; 25]) {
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

            let da = _mm256_xor_si256(bcu, rol64::<1, 63>(bce));
            let de = _mm256_xor_si256(bca, rol64::<1, 63>(bci));
            let di = _mm256_xor_si256(bce, rol64::<1, 63>(bco));
            let do_ = _mm256_xor_si256(bci, rol64::<1, 63>(bcu));
            let du = _mm256_xor_si256(bco, rol64::<1, 63>(bca));

            let t0 = _mm256_xor_si256(aba, da);
            let t1 = rol64::<44, 20>(_mm256_xor_si256(age, de));
            let t2 = rol64::<43, 21>(_mm256_xor_si256(aki, di));
            let t3 = rol64::<21, 43>(_mm256_xor_si256(amo, do_));
            let t4 = rol64::<14, 50>(_mm256_xor_si256(asu, du));
            let eba = _mm256_xor_si256(
                _mm256_xor_si256(t0, _mm256_andnot_si256(t1, t2)),
                _mm256_set1_epi64x(RC[round] as i64),
            );
            let ebe = _mm256_xor_si256(t1, _mm256_andnot_si256(t2, t3));
            let ebi = _mm256_xor_si256(t2, _mm256_andnot_si256(t3, t4));
            let ebo = _mm256_xor_si256(t3, _mm256_andnot_si256(t4, t0));
            let ebu = _mm256_xor_si256(t4, _mm256_andnot_si256(t0, t1));

            let t0 = rol64::<28, 36>(_mm256_xor_si256(abo, do_));
            let t1 = rol64::<20, 44>(_mm256_xor_si256(agu, du));
            let t2 = rol64::<3, 61>(_mm256_xor_si256(aka, da));
            let t3 = rol64::<45, 19>(_mm256_xor_si256(ame, de));
            let t4 = rol64::<61, 3>(_mm256_xor_si256(asi, di));
            let ega = _mm256_xor_si256(t0, _mm256_andnot_si256(t1, t2));
            let ege = _mm256_xor_si256(t1, _mm256_andnot_si256(t2, t3));
            let egi = _mm256_xor_si256(t2, _mm256_andnot_si256(t3, t4));
            let ego = _mm256_xor_si256(t3, _mm256_andnot_si256(t4, t0));
            let egu = _mm256_xor_si256(t4, _mm256_andnot_si256(t0, t1));

            let t0 = rol64::<1, 63>(_mm256_xor_si256(abe, de));
            let t1 = rol64::<6, 58>(_mm256_xor_si256(agi, di));
            let t2 = rol64::<25, 39>(_mm256_xor_si256(ako, do_));
            let t3 = rol64::<8, 56>(_mm256_xor_si256(amu, du));
            let t4 = rol64::<18, 46>(_mm256_xor_si256(asa, da));
            let eka = _mm256_xor_si256(t0, _mm256_andnot_si256(t1, t2));
            let eke = _mm256_xor_si256(t1, _mm256_andnot_si256(t2, t3));
            let eki = _mm256_xor_si256(t2, _mm256_andnot_si256(t3, t4));
            let eko = _mm256_xor_si256(t3, _mm256_andnot_si256(t4, t0));
            let eku = _mm256_xor_si256(t4, _mm256_andnot_si256(t0, t1));

            let t0 = rol64::<27, 37>(_mm256_xor_si256(abu, du));
            let t1 = rol64::<36, 28>(_mm256_xor_si256(aga, da));
            let t2 = rol64::<10, 54>(_mm256_xor_si256(ake, de));
            let t3 = rol64::<15, 49>(_mm256_xor_si256(ami, di));
            let t4 = rol64::<56, 8>(_mm256_xor_si256(aso, do_));
            let ema = _mm256_xor_si256(t0, _mm256_andnot_si256(t1, t2));
            let eme = _mm256_xor_si256(t1, _mm256_andnot_si256(t2, t3));
            let emi = _mm256_xor_si256(t2, _mm256_andnot_si256(t3, t4));
            let emo = _mm256_xor_si256(t3, _mm256_andnot_si256(t4, t0));
            let emu = _mm256_xor_si256(t4, _mm256_andnot_si256(t0, t1));

            let t0 = rol64::<62, 2>(_mm256_xor_si256(abi, di));
            let t1 = rol64::<55, 9>(_mm256_xor_si256(ago, do_));
            let t2 = rol64::<39, 25>(_mm256_xor_si256(aku, du));
            let t3 = rol64::<41, 23>(_mm256_xor_si256(ama, da));
            let t4 = rol64::<2, 62>(_mm256_xor_si256(ase, de));
            let esa = _mm256_xor_si256(t0, _mm256_andnot_si256(t1, t2));
            let ese = _mm256_xor_si256(t1, _mm256_andnot_si256(t2, t3));
            let esi = _mm256_xor_si256(t2, _mm256_andnot_si256(t3, t4));
            let eso = _mm256_xor_si256(t3, _mm256_andnot_si256(t4, t0));
            let esu = _mm256_xor_si256(t4, _mm256_andnot_si256(t0, t1));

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

/// Absorb 4 × 34-byte SHAKE128 seeds (`rho || s || r`) and squeeze 5 blocks (840 B) per lane.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn shake128_34_x4_5blk(
    rho: &[u8; 32],
    sr: &[(u8, u8); 4],
    outs: &mut [[u8; 5 * SHAKE128_RATE]; 4],
    active: usize,
) {
    unsafe {
        let mut st = [_mm256_setzero_si256(); 25];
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
            st[i] = _mm256_set1_epi64x(w as i64);
        }
        st[4] = _mm256_set_epi64x(
            ((sr[3].0 as u64) | ((sr[3].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
            ((sr[2].0 as u64) | ((sr[2].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
            ((sr[1].0 as u64) | ((sr[1].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
            ((sr[0].0 as u64) | ((sr[0].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
        );
        st[SHAKE128_RATE / 8 - 1] = _mm256_set1_epi64x((1u64 << 63) as i64);

        let mut lane_words = [[0u64; 4]; 21];
        for b in 0..5 {
            keccak_f1600_x4(&mut st);
            for w in 0..21 {
                _mm256_storeu_si256(lane_words[w].as_mut_ptr().cast(), st[w]);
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

/// Absorb 4 × 66-byte SHAKE256 seeds (`rhop || nonce_le`) and squeeze `BLOCKS` blocks per lane.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn shake256_66_x4_blocks<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    nonces: &[u16; 4],
    outs: &mut [[u8; BUF_LEN]],
    active: usize,
) {
    debug_assert_eq!(BUF_LEN, BLOCKS * SHAKE256_RATE);
    unsafe {
        let mut st = [_mm256_setzero_si256(); 25];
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
            st[i] = _mm256_set1_epi64x(w as i64);
        }
        st[8] = _mm256_set_epi64x(
            ((nonces[3] as u64) | (0x1Fu64 << 16)) as i64,
            ((nonces[2] as u64) | (0x1Fu64 << 16)) as i64,
            ((nonces[1] as u64) | (0x1Fu64 << 16)) as i64,
            ((nonces[0] as u64) | (0x1Fu64 << 16)) as i64,
        );
        st[SHAKE256_RATE / 8 - 1] = _mm256_set1_epi64x((1u64 << 63) as i64);

        let mut lane_words = [[0u64; 4]; 17];
        for b in 0..BLOCKS {
            keccak_f1600_x4(&mut st);
            for w in 0..17 {
                _mm256_storeu_si256(lane_words[w].as_mut_ptr().cast(), st[w]);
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
