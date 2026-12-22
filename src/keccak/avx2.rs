//! x86_64 AVX2 4-way batched Keccak-f\[1600\] (`SHAKE128` / `SHAKE256`).

use core::arch::x86_64::*;

use crate::keccak::scalar::{RC, SHAKE128_RATE, SHAKE256_RATE};

#[inline(always)]
unsafe fn rol64<const L: i32, const R: i32>(x: __m256i) -> __m256i {
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe {
        let l = _mm256_slli_epi64::<L>(x);
        let r = _mm256_srli_epi64::<R>(x);
        _mm256_or_si256(l, r)
    }
}

#[inline(always)]
unsafe fn xor5(a: __m256i, b: __m256i, c: __m256i, d: __m256i, e: __m256i) -> __m256i {
    // SAFETY: Caller has enabled `avx2` target feature.
    unsafe {
        _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d)),
            e,
        )
    }
}

/// In-register 4x4 `u64` transpose and 32-byte unaligned stores directly into `outs[0..active]`.
#[inline(always)]
unsafe fn transpose_store_4x4<const BUF_LEN: usize>(
    r0: __m256i,
    r1: __m256i,
    r2: __m256i,
    r3: __m256i,
    outs: &mut [[u8; BUF_LEN]],
    off: usize,
    active: usize,
) {
    debug_assert!(active <= 4 && outs.len() >= active && off + 32 <= BUF_LEN);
    // SAFETY: Caller has enabled `avx2` and guarantees `outs.len() >= active` and `off + 32 <= BUF_LEN`.
    unsafe {
        let t0 = _mm256_unpacklo_epi64(r0, r1);
        let t1 = _mm256_unpackhi_epi64(r0, r1);
        let t2 = _mm256_unpacklo_epi64(r2, r3);
        let t3 = _mm256_unpackhi_epi64(r2, r3);

        if active == 4 {
            let o0 = _mm256_permute2x128_si256::<0x20>(t0, t2);
            let o1 = _mm256_permute2x128_si256::<0x20>(t1, t3);
            let o2 = _mm256_permute2x128_si256::<0x31>(t0, t2);
            let o3 = _mm256_permute2x128_si256::<0x31>(t1, t3);
            _mm256_storeu_si256(outs[0].as_mut_ptr().add(off).cast(), o0);
            _mm256_storeu_si256(outs[1].as_mut_ptr().add(off).cast(), o1);
            _mm256_storeu_si256(outs[2].as_mut_ptr().add(off).cast(), o2);
            _mm256_storeu_si256(outs[3].as_mut_ptr().add(off).cast(), o3);
        } else {
            if active >= 1 {
                let o0 = _mm256_permute2x128_si256::<0x20>(t0, t2);
                _mm256_storeu_si256(outs[0].as_mut_ptr().add(off).cast(), o0);
            }
            if active >= 2 {
                let o1 = _mm256_permute2x128_si256::<0x20>(t1, t3);
                _mm256_storeu_si256(outs[1].as_mut_ptr().add(off).cast(), o1);
            }
            if active >= 3 {
                let o2 = _mm256_permute2x128_si256::<0x31>(t0, t2);
                _mm256_storeu_si256(outs[2].as_mut_ptr().add(off).cast(), o2);
            }
        }
    }
}

/// Store one transposed `u64` state word across `outs[0..active]` directly without a stack bounce.
#[inline(always)]
unsafe fn store_word_x4<const BUF_LEN: usize>(
    w: __m256i,
    outs: &mut [[u8; BUF_LEN]],
    off: usize,
    active: usize,
) {
    debug_assert!(active <= 4 && outs.len() >= active && off + 8 <= BUF_LEN);
    // SAFETY: Caller has enabled `avx2` and guarantees `outs.len() >= active` and `off + 8 <= BUF_LEN`.
    unsafe {
        let lo = _mm256_castsi256_si128(w);
        let hi = _mm256_extracti128_si256::<1>(w);
        if active == 4 {
            outs[0].as_mut_ptr().add(off).cast::<u64>().write_unaligned((_mm_cvtsi128_si64(lo) as u64).to_le());
            outs[1].as_mut_ptr().add(off).cast::<u64>().write_unaligned((_mm_extract_epi64::<1>(lo) as u64).to_le());
            outs[2].as_mut_ptr().add(off).cast::<u64>().write_unaligned((_mm_cvtsi128_si64(hi) as u64).to_le());
            outs[3].as_mut_ptr().add(off).cast::<u64>().write_unaligned((_mm_extract_epi64::<1>(hi) as u64).to_le());
        } else {
            if active >= 1 {
                outs[0].as_mut_ptr().add(off).cast::<u64>().write_unaligned((_mm_cvtsi128_si64(lo) as u64).to_le());
            }
            if active >= 2 {
                outs[1].as_mut_ptr().add(off).cast::<u64>().write_unaligned((_mm_extract_epi64::<1>(lo) as u64).to_le());
            }
            if active >= 3 {
                outs[2].as_mut_ptr().add(off).cast::<u64>().write_unaligned((_mm_cvtsi128_si64(hi) as u64).to_le());
            }
        }
    }
}

#[cfg(feature = "zeroize")]
#[inline(always)]
unsafe fn zeroize_ymm_state(state: &mut [__m256i; 25]) {
    // SAFETY: `state` is a valid mutable reference to 25 `__m256i` values.
    // `write_volatile` + compiler fence prevents dead-store elimination.
    unsafe {
        let z = _mm256_setzero_si256();
        for x in state.iter_mut() {
            core::ptr::write_volatile(x, z);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// 4-way parallel Keccak-f\[1600\] permutation on 4 independent 25-lane states transposed
/// into `[__m256i; 25]`.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn keccak_f1600_x4(state: &mut [__m256i; 25]) {
    // SAFETY: Function requires `avx2`. `state` is a valid mutable array of 25 `__m256i` lanes.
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
                _mm256_set1_epi64x(rc as i64),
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

/// Absorb 4 × 34-byte SHAKE128 seeds (`rho || s || r`) and squeeze 5 blocks (840 B) directly
/// into `outs[0..active]` via in-register 4x4 AVX2 transpose (zero stack bounce).
///
/// # Safety
/// Caller must ensure AVX2 is supported, `active <= 4`, and `outs.len() >= active`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn shake128_34_x4_5blk(
    rho: &[u8; 32],
    sr: &[(u8, u8); 4],
    outs: &mut [[u8; 5 * SHAKE128_RATE]],
    active: usize,
) {
    assert!(active <= 4 && outs.len() >= active);
    // SAFETY: Function requires `avx2`. `outs` has at least `active` buffers of `5 * 168 = 840` bytes;
    // block offsets `base = b * 168` satisfy `base + 160 + 8 = base + 168 <= 840`.
    unsafe {
        let mut st = [_mm256_setzero_si256(); 25];
        for i in 0..4 {
            let w = u64::from_le(rho.as_ptr().add(8 * i).cast::<u64>().read_unaligned());
            st[i] = _mm256_set1_epi64x(w as i64);
        }
        st[4] = _mm256_set_epi64x(
            ((sr[3].0 as u64) | ((sr[3].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
            ((sr[2].0 as u64) | ((sr[2].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
            ((sr[1].0 as u64) | ((sr[1].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
            ((sr[0].0 as u64) | ((sr[0].1 as u64) << 8) | (0x1Fu64 << 16)) as i64,
        );
        st[SHAKE128_RATE / 8 - 1] = _mm256_set1_epi64x((1u64 << 63) as i64);

        for b in 0..5 {
            keccak_f1600_x4(&mut st);
            let base = b * SHAKE128_RATE;
            transpose_store_4x4(st[0], st[1], st[2], st[3], outs, base, active);
            transpose_store_4x4(st[4], st[5], st[6], st[7], outs, base + 32, active);
            transpose_store_4x4(st[8], st[9], st[10], st[11], outs, base + 64, active);
            transpose_store_4x4(st[12], st[13], st[14], st[15], outs, base + 96, active);
            transpose_store_4x4(st[16], st[17], st[18], st[19], outs, base + 128, active);
            store_word_x4(st[20], outs, base + 160, active);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn store_shake256_block_x4<const BUF_LEN: usize>(
    st: &[__m256i; 25],
    outs: &mut [[u8; BUF_LEN]],
    base: usize,
    active: usize,
    last_words: &mut [u64; 4],
) {
    // SAFETY: Caller guarantees AVX2, `active <= 4`, `outs.len() >= active`,
    // and `base + SHAKE256_RATE <= BUF_LEN`.
    unsafe {
        transpose_store_4x4(st[0], st[1], st[2], st[3], outs, base, active);
        transpose_store_4x4(st[4], st[5], st[6], st[7], outs, base + 32, active);
        transpose_store_4x4(st[8], st[9], st[10], st[11], outs, base + 64, active);
        transpose_store_4x4(st[12], st[13], st[14], st[15], outs, base + 96, active);
        _mm256_storeu_si256(last_words.as_mut_ptr().cast(), st[16]);
        for lane in 0..active {
            outs[lane]
                .as_mut_ptr()
                .add(base + 128)
                .cast::<u64>()
                .write_unaligned(last_words[lane].to_le());
        }
    }
}

/// Absorb 4 × 66-byte SHAKE256 seeds (`rhop || nonce_le`) and squeeze `BLOCKS` blocks directly
/// into `outs[0..active]` via in-register 4x4 AVX2 transpose (zero stack bounce).
///
/// # Safety
/// Caller must ensure AVX2 is supported, `active <= 4`, `outs.len() >= active`, and
/// `BUF_LEN == BLOCKS * SHAKE256_RATE`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn shake256_66_x4_blocks<const BLOCKS: usize, const BUF_LEN: usize>(
    rhop: &[u8; 64],
    nonces: &[u16; 4],
    outs: &mut [[u8; BUF_LEN]],
    active: usize,
) {
    assert!(active <= 4 && outs.len() >= active && BUF_LEN == BLOCKS * SHAKE256_RATE);
    // SAFETY: Function requires `avx2`. `outs` has at least `active` buffers of `BLOCKS * 136` bytes;
    // block offsets `base = b * 136` satisfy `base + 128 + 8 = base + 136 <= BUF_LEN`.
    unsafe {
        let mut st = [_mm256_setzero_si256(); 25];
        for i in 0..8 {
            let w = u64::from_le(rhop.as_ptr().add(8 * i).cast::<u64>().read_unaligned());
            st[i] = _mm256_set1_epi64x(w as i64);
        }
        st[8] = _mm256_set_epi64x(
            ((nonces[3] as u64) | (0x1Fu64 << 16)) as i64,
            ((nonces[2] as u64) | (0x1Fu64 << 16)) as i64,
            ((nonces[1] as u64) | (0x1Fu64 << 16)) as i64,
            ((nonces[0] as u64) | (0x1Fu64 << 16)) as i64,
        );
        st[SHAKE256_RATE / 8 - 1] = _mm256_set1_epi64x((1u64 << 63) as i64);

        let mut last_words = [0u64; 4];
        for b in 0..BLOCKS {
            keccak_f1600_x4(&mut st);
            store_shake256_block_x4(&st, outs, b * SHAKE256_RATE, active, &mut last_words);
        }
        #[cfg(feature = "zeroize")]
        {
            use zeroize::Zeroize;
            zeroize_ymm_state(&mut st);
            last_words.zeroize();
            // Overwrite spilled YMM register slots inside `keccak_f1600_x4`'s frame
            // (25 state lanes exceed x86-64's 16 YMM registers at every opt-level).
            keccak_f1600_x4(core::hint::black_box(&mut st));
            zeroize_ymm_state(&mut st);
        }
    }
}
