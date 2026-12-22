//! Fast pure-Rust scalar Keccak-f\[1600\] and SHAKE128/SHAKE256 sponge states.
//!
//! Uses XKCP 6-lane complementing (`{abe, abi, ago, aki, ami, asa}`) to cut NOT operations
//! from 25 down to 5 per round (100% safe Rust).

#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

pub(crate) const SHAKE128_RATE: usize = 168;
pub(crate) const SHAKE256_RATE: usize = 136;

/// Keccak-f\[1600\] round constants (24 rounds).
pub(crate) const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Keccak-f\[1600\] 24-round scalar permutation (lane-complemented, 2-round unrolled).
///
/// Maintained complement mask: `{abe, abi, ago, aki, ami, asa}` (indices `1, 2, 8, 12, 17, 20`),
/// reducing per-round inversions from 25 down to 5 with zero `unsafe` code.
#[inline]
pub(crate) fn keccak_f1600_x1(state: &mut [u64; 25]) {
    let mut aba = state[0];
    let mut abe = !state[1];
    let mut abi = !state[2];
    let mut abo = state[3];
    let mut abu = state[4];
    let mut aga = state[5];
    let mut age = state[6];
    let mut agi = state[7];
    let mut ago = !state[8];
    let mut agu = state[9];
    let mut aka = state[10];
    let mut ake = state[11];
    let mut aki = !state[12];
    let mut ako = state[13];
    let mut aku = state[14];
    let mut ama = state[15];
    let mut ame = state[16];
    let mut ami = !state[17];
    let mut amo = state[18];
    let mut amu = state[19];
    let mut asa = !state[20];
    let mut ase = state[21];
    let mut asi = state[22];
    let mut aso = state[23];
    let mut asu = state[24];

    for round in (0..24).step_by(2) {
        // Round 0 (5 NOTs total).
        let bca = aba ^ aga ^ aka ^ ama ^ asa;
        let bce = abe ^ age ^ ake ^ ame ^ ase;
        let bci = abi ^ agi ^ aki ^ ami ^ asi;
        let bco = abo ^ ago ^ ako ^ amo ^ aso;
        let bcu = abu ^ agu ^ aku ^ amu ^ asu;

        let da = bcu ^ bce.rotate_left(1);
        let de = bca ^ bci.rotate_left(1);
        let di = bce ^ bco.rotate_left(1);
        let do_ = bci ^ bcu.rotate_left(1);
        let du = bco ^ bca.rotate_left(1);

        // Row b: p = (1, 0, 1, 1, 0) -> q = (0, 1, 1, 0, 0)
        let t0 = aba ^ da;
        let t1 = (age ^ de).rotate_left(44);
        let t2 = (aki ^ di).rotate_left(43);
        let t3 = (amo ^ do_).rotate_left(21);
        let t4 = (asu ^ du).rotate_left(14);
        let eba = t0 ^ (t1 | t2) ^ RC[round];
        let ebe = t1 ^ (t3 | !t2);
        let ebi = t2 ^ (t3 & t4);
        let ebo = t3 ^ (t4 | t0);
        let ebu = t4 ^ (t0 & t1);

        // Row g: p = (1, 0, 1, 0, 0) -> q = (0, 0, 0, 1, 0)
        let t0 = (abo ^ do_).rotate_left(28);
        let t1 = (agu ^ du).rotate_left(20);
        let t2 = (aka ^ da).rotate_left(3);
        let t3 = (ame ^ de).rotate_left(45);
        let t4 = (asi ^ di).rotate_left(61);
        let ega = t0 ^ (t1 | t2);
        let ege = t1 ^ (t2 & t3);
        let egi = t2 ^ (t3 | !t4);
        let ego = t3 ^ (t4 | t0);
        let egu = t4 ^ (t0 & t1);

        // Row k: p = (1, 0, 1, 0, 0) -> q = (0, 0, 1, 0, 0)
        let t0 = (abe ^ de).rotate_left(1);
        let t1 = (agi ^ di).rotate_left(6);
        let t2 = (ako ^ do_).rotate_left(25);
        let t3 = (amu ^ du).rotate_left(8);
        let t4 = (asa ^ da).rotate_left(18);
        let nt3 = !t3;
        let eka = t0 ^ (t1 | t2);
        let eke = t1 ^ (t2 & t3);
        let eki = t2 ^ (nt3 & t4);
        let eko = nt3 ^ (t4 | t0);
        let eku = t4 ^ (t0 & t1);

        // Row m: p = (0, 1, 0, 1, 1) -> q = (0, 0, 1, 0, 0)
        let t0 = (abu ^ du).rotate_left(27);
        let t1 = (aga ^ da).rotate_left(36);
        let t2 = (ake ^ de).rotate_left(10);
        let t3 = (ami ^ di).rotate_left(15);
        let t4 = (aso ^ do_).rotate_left(56);
        let nt3 = !t3;
        let ema = t0 ^ (t1 & t2);
        let eme = t1 ^ (t2 | t3);
        let emi = t2 ^ (nt3 | t4);
        let emo = nt3 ^ (t4 & t0);
        let emu = t4 ^ (t0 | t1);

        // Row s: p = (1, 0, 0, 1, 0) -> q = (1, 0, 0, 0, 0)
        let t0 = (abi ^ di).rotate_left(62);
        let t1 = (ago ^ do_).rotate_left(55);
        let t2 = (aku ^ du).rotate_left(39);
        let t3 = (ama ^ da).rotate_left(41);
        let t4 = (ase ^ de).rotate_left(2);
        let nt1 = !t1;
        let esa = t0 ^ (nt1 & t2);
        let ese = nt1 ^ (t2 | t3);
        let esi = t2 ^ (t3 & t4);
        let eso = t3 ^ (t4 | t0);
        let esu = t4 ^ (t0 & t1);

        // Round 1 (5 NOTs total).
        let bca = eba ^ ega ^ eka ^ ema ^ esa;
        let bce = ebe ^ ege ^ eke ^ eme ^ ese;
        let bci = ebi ^ egi ^ eki ^ emi ^ esi;
        let bco = ebo ^ ego ^ eko ^ emo ^ eso;
        let bcu = ebu ^ egu ^ eku ^ emu ^ esu;

        let da = bcu ^ bce.rotate_left(1);
        let de = bca ^ bci.rotate_left(1);
        let di = bce ^ bco.rotate_left(1);
        let do_ = bci ^ bcu.rotate_left(1);
        let du = bco ^ bca.rotate_left(1);

        let t0 = eba ^ da;
        let t1 = (ege ^ de).rotate_left(44);
        let t2 = (eki ^ di).rotate_left(43);
        let t3 = (emo ^ do_).rotate_left(21);
        let t4 = (esu ^ du).rotate_left(14);
        aba = t0 ^ (t1 | t2) ^ RC[round + 1];
        abe = t1 ^ (t3 | !t2);
        abi = t2 ^ (t3 & t4);
        abo = t3 ^ (t4 | t0);
        abu = t4 ^ (t0 & t1);

        let t0 = (ebo ^ do_).rotate_left(28);
        let t1 = (egu ^ du).rotate_left(20);
        let t2 = (eka ^ da).rotate_left(3);
        let t3 = (eme ^ de).rotate_left(45);
        let t4 = (esi ^ di).rotate_left(61);
        aga = t0 ^ (t1 | t2);
        age = t1 ^ (t2 & t3);
        agi = t2 ^ (t3 | !t4);
        ago = t3 ^ (t4 | t0);
        agu = t4 ^ (t0 & t1);

        let t0 = (ebe ^ de).rotate_left(1);
        let t1 = (egi ^ di).rotate_left(6);
        let t2 = (eko ^ do_).rotate_left(25);
        let t3 = (emu ^ du).rotate_left(8);
        let t4 = (esa ^ da).rotate_left(18);
        let nt3 = !t3;
        aka = t0 ^ (t1 | t2);
        ake = t1 ^ (t2 & t3);
        aki = t2 ^ (nt3 & t4);
        ako = nt3 ^ (t4 | t0);
        aku = t4 ^ (t0 & t1);

        let t0 = (ebu ^ du).rotate_left(27);
        let t1 = (ega ^ da).rotate_left(36);
        let t2 = (eke ^ de).rotate_left(10);
        let t3 = (emi ^ di).rotate_left(15);
        let t4 = (eso ^ do_).rotate_left(56);
        let nt3 = !t3;
        ama = t0 ^ (t1 & t2);
        ame = t1 ^ (t2 | t3);
        ami = t2 ^ (nt3 | t4);
        amo = nt3 ^ (t4 & t0);
        amu = t4 ^ (t0 | t1);

        let t0 = (ebi ^ di).rotate_left(62);
        let t1 = (ego ^ do_).rotate_left(55);
        let t2 = (eku ^ du).rotate_left(39);
        let t3 = (ema ^ da).rotate_left(41);
        let t4 = (ese ^ de).rotate_left(2);
        let nt1 = !t1;
        asa = t0 ^ (nt1 & t2);
        ase = nt1 ^ (t2 | t3);
        asi = t2 ^ (t3 & t4);
        aso = t3 ^ (t4 | t0);
        asu = t4 ^ (t0 & t1);
    }

    state[0] = aba;
    state[1] = !abe;
    state[2] = !abi;
    state[3] = abo;
    state[4] = abu;
    state[5] = aga;
    state[6] = age;
    state[7] = agi;
    state[8] = !ago;
    state[9] = agu;
    state[10] = aka;
    state[11] = ake;
    state[12] = !aki;
    state[13] = ako;
    state[14] = aku;
    state[15] = ama;
    state[16] = ame;
    state[17] = !ami;
    state[18] = amo;
    state[19] = amu;
    state[20] = !asa;
    state[21] = ase;
    state[22] = asi;
    state[23] = aso;
    state[24] = asu;
}

/// Zero-allocation SHAKE sponge state generic over rate (168 for SHAKE128, 136 for SHAKE256).
#[derive(Clone)]
pub(crate) struct ShakeState<const RATE: usize> {
    pub(crate) s: [u64; 25],
    pos: usize,
}

pub(crate) type Shake128State = ShakeState<SHAKE128_RATE>;
pub(crate) type Shake256State = ShakeState<SHAKE256_RATE>;

impl<const RATE: usize> Default for ShakeState<RATE> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn xor_block_words<const RATE: usize>(s: &mut [u64; 25], block: &[u8]) {
    let words = RATE / 8;
    for w in 0..words {
        let base = w * 8;
        s[w] ^= u64::from_le_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
            block[base + 4],
            block[base + 5],
            block[base + 6],
            block[base + 7],
        ]);
    }
}

#[inline(always)]
fn store_block_words<const RATE: usize>(s: &[u64; 25], out: &mut [u8]) {
    let words = RATE / 8;
    for w in 0..words {
        let b = s[w].to_le_bytes();
        let dst = &mut out[w * 8..w * 8 + 8];
        dst[0] = b[0];
        dst[1] = b[1];
        dst[2] = b[2];
        dst[3] = b[3];
        dst[4] = b[4];
        dst[5] = b[5];
        dst[6] = b[6];
        dst[7] = b[7];
    }
}

impl<const RATE: usize> ShakeState<RATE> {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        const { assert!(RATE == SHAKE128_RATE || RATE == SHAKE256_RATE) };
        Self {
            s: [0u64; 25],
            pos: 0,
        }
    }

    /// Absorb `data` into the sponge (call only before `finalize`).
    #[inline]
    pub(crate) fn absorb(&mut self, mut data: &[u8]) {
        // Fill partial block if pos != 0 using word-wise XOR once 8-byte aligned.
        if self.pos > 0 {
            let take = data.len().min(RATE - self.pos);
            let (mut p, rest) = (self.pos, &data[..take]);
            let mut off = 0usize;
            while off < take && (p & 7) != 0 {
                self.s[p / 8] ^= (rest[off] as u64) << ((p & 7) * 8);
                p += 1;
                off += 1;
            }
            while off + 8 <= take {
                self.s[p / 8] ^= u64::from_le_bytes([
                    rest[off],
                    rest[off + 1],
                    rest[off + 2],
                    rest[off + 3],
                    rest[off + 4],
                    rest[off + 5],
                    rest[off + 6],
                    rest[off + 7],
                ]);
                p += 8;
                off += 8;
            }
            while off < take {
                self.s[p / 8] ^= (rest[off] as u64) << ((p & 7) * 8);
                p += 1;
                off += 1;
            }
            self.pos = p;
            data = &data[take..];
            if self.pos == RATE {
                keccak_f1600_x1(&mut self.s);
                self.pos = 0;
            }
        }

        // Full rate blocks.
        while data.len() >= RATE {
            let (block, rest) = data.split_at(RATE);
            xor_block_words::<RATE>(&mut self.s, block);
            keccak_f1600_x1(&mut self.s);
            data = rest;
        }

        // Remainder (word-wise + tail bytes).
        if !data.is_empty() {
            let mut off = 0usize;
            let mut w = 0usize;
            while off + 8 <= data.len() {
                self.s[w] ^= u64::from_le_bytes([
                    data[off],
                    data[off + 1],
                    data[off + 2],
                    data[off + 3],
                    data[off + 4],
                    data[off + 5],
                    data[off + 6],
                    data[off + 7],
                ]);
                off += 8;
                w += 1;
            }
            let tail = &data[off..];
            if !tail.is_empty() {
                let mut word = 0u64;
                for (j, &b) in tail.iter().enumerate() {
                    word |= (b as u64) << (j * 8);
                }
                self.s[w] ^= word;
            }
            self.pos = data.len();
        }
    }

    /// Apply SHAKE domain separator (`0x1F`) and final `0x80` bit, and permute.
    #[inline]
    pub(crate) fn finalize(&mut self) {
        self.s[self.pos / 8] ^= 0x1Fu64 << ((self.pos & 7) * 8);
        self.s[RATE / 8 - 1] ^= 1u64 << 63;
        keccak_f1600_x1(&mut self.s);
        self.pos = 0;
    }

    /// Squeeze `out.len()` bytes (call only after `finalize`).
    #[inline]
    pub(crate) fn squeeze(&mut self, mut out: &mut [u8]) {
        if self.pos > 0 {
            let take = out.len().min(RATE - self.pos);
            let (head, tail) = out.split_at_mut(take);
            let mut p = self.pos;
            let mut off = 0usize;
            while off < take && (p & 7) != 0 {
                head[off] = (self.s[p / 8] >> ((p & 7) * 8)) as u8;
                p += 1;
                off += 1;
            }
            while off + 8 <= take {
                let b = self.s[p / 8].to_le_bytes();
                head[off] = b[0];
                head[off + 1] = b[1];
                head[off + 2] = b[2];
                head[off + 3] = b[3];
                head[off + 4] = b[4];
                head[off + 5] = b[5];
                head[off + 6] = b[6];
                head[off + 7] = b[7];
                p += 8;
                off += 8;
            }
            while off < take {
                head[off] = (self.s[p / 8] >> ((p & 7) * 8)) as u8;
                p += 1;
                off += 1;
            }
            self.pos = p;
            out = tail;
            if self.pos == RATE && !out.is_empty() {
                keccak_f1600_x1(&mut self.s);
                self.pos = 0;
            }
        }

        while out.len() >= RATE {
            let (block, rest) = out.split_at_mut(RATE);
            store_block_words::<RATE>(&self.s, block);
            out = rest;
            if !out.is_empty() {
                keccak_f1600_x1(&mut self.s);
            } else {
                self.pos = RATE;
            }
        }

        if !out.is_empty() {
            if self.pos == RATE {
                keccak_f1600_x1(&mut self.s);
                self.pos = 0;
            }
            let mut off = 0usize;
            let mut w = 0usize;
            while off + 8 <= out.len() {
                let b = self.s[w].to_le_bytes();
                out[off] = b[0];
                out[off + 1] = b[1];
                out[off + 2] = b[2];
                out[off + 3] = b[3];
                out[off + 4] = b[4];
                out[off + 5] = b[5];
                out[off + 6] = b[6];
                out[off + 7] = b[7];
                off += 8;
                w += 1;
            }
            let rem = &mut out[off..];
            if !rem.is_empty() {
                let bytes = self.s[w].to_le_bytes();
                for (dst, &src) in rem.iter_mut().zip(bytes.iter()) {
                    *dst = src;
                }
            }
            self.pos = out.len();
        }
    }

    /// Squeeze one full rate block into `out`.
    #[inline]
    pub(crate) fn squeeze_block(&mut self, out: &mut [u8; RATE]) {
        debug_assert_eq!(self.pos, 0);
        store_block_words::<RATE>(&self.s, out);
        keccak_f1600_x1(&mut self.s);
    }
}

impl<const RATE: usize> Drop for ShakeState<RATE> {
    #[inline]
    fn drop(&mut self) {
        #[cfg(feature = "zeroize")]
        self.s.zeroize();
    }
}

/// Absorb a 34-byte seed (`rho || s || r`) into SHAKE128 and squeeze `BLOCKS` full blocks.
#[inline]
pub(crate) fn shake128_34_squeeze_blocks<const BLOCKS: usize>(
    rho: &[u8; 32],
    s: u8,
    r: u8,
    out: &mut [u8],
) -> Shake128State {
    debug_assert_eq!(out.len(), BLOCKS * SHAKE128_RATE);
    let mut st = Shake128State::new();
    for i in 0..4 {
        let base = 8 * i;
        st.s[i] = u64::from_le_bytes([
            rho[base],
            rho[base + 1],
            rho[base + 2],
            rho[base + 3],
            rho[base + 4],
            rho[base + 5],
            rho[base + 6],
            rho[base + 7],
        ]);
    }
    st.s[4] = (s as u64) | ((r as u64) << 8) | (0x1Fu64 << 16);
    st.s[SHAKE128_RATE / 8 - 1] = 1u64 << 63;
    keccak_f1600_x1(&mut st.s);
    for b in 0..BLOCKS {
        store_block_words::<SHAKE128_RATE>(
            &st.s,
            &mut out[b * SHAKE128_RATE..(b + 1) * SHAKE128_RATE],
        );
        keccak_f1600_x1(&mut st.s);
    }
    st.pos = 0;
    st
}

#[inline(never)]
fn keccak_f1600_x1_noinline(state: &mut [u64; 25]) {
    keccak_f1600_x1(state);
}

/// Absorb a 66-byte seed (`rhop || nonce_le`) into SHAKE256, squeeze `BLOCKS` full blocks,
/// and scrub the permutation frame without returning the `Shake256State`.
#[inline(never)]
pub(crate) fn shake256_66_squeeze_only<const BLOCKS: usize>(
    rhop: &[u8; 64],
    nonce: u16,
    out: &mut [u8],
) {
    debug_assert_eq!(out.len(), BLOCKS * SHAKE256_RATE);
    let mut st = Shake256State::new();
    for i in 0..8 {
        let base = 8 * i;
        st.s[i] = u64::from_le_bytes([
            rhop[base],
            rhop[base + 1],
            rhop[base + 2],
            rhop[base + 3],
            rhop[base + 4],
            rhop[base + 5],
            rhop[base + 6],
            rhop[base + 7],
        ]);
    }
    st.s[8] = (nonce as u64) | (0x1Fu64 << 16);
    st.s[SHAKE256_RATE / 8 - 1] = 1u64 << 63;
    for b in 0..BLOCKS {
        keccak_f1600_x1_noinline(&mut st.s);
        store_block_words::<SHAKE256_RATE>(
            &st.s,
            &mut out[b * SHAKE256_RATE..(b + 1) * SHAKE256_RATE],
        );
    }
    #[cfg(feature = "zeroize")]
    {
        st.s.zeroize();
        // Overwrite any spilled scalar GPR slots inside `keccak_f1600_x1_noinline`'s frame.
        keccak_f1600_x1_noinline(core::hint::black_box(&mut st.s));
        st.s.zeroize();
    }
}

/// Absorb a 66-byte seed (`rhop || nonce_le`) into SHAKE256 and squeeze `BLOCKS` full blocks.
#[inline]
pub(crate) fn shake256_66_squeeze_blocks<const BLOCKS: usize>(
    rhop: &[u8; 64],
    nonce: u16,
    out: &mut [u8],
) -> Shake256State {
    debug_assert_eq!(out.len(), BLOCKS * SHAKE256_RATE);
    let mut st = Shake256State::new();
    for i in 0..8 {
        let base = 8 * i;
        st.s[i] = u64::from_le_bytes([
            rhop[base],
            rhop[base + 1],
            rhop[base + 2],
            rhop[base + 3],
            rhop[base + 4],
            rhop[base + 5],
            rhop[base + 6],
            rhop[base + 7],
        ]);
    }
    st.s[8] = (nonce as u64) | (0x1Fu64 << 16);
    st.s[SHAKE256_RATE / 8 - 1] = 1u64 << 63;
    keccak_f1600_x1(&mut st.s);
    for b in 0..BLOCKS {
        store_block_words::<SHAKE256_RATE>(
            &st.s,
            &mut out[b * SHAKE256_RATE..(b + 1) * SHAKE256_RATE],
        );
        keccak_f1600_x1(&mut st.s);
    }
    st.pos = 0;
    st
}
