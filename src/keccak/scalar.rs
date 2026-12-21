//! Fast pure-Rust scalar Keccak-f[1600] and SHAKE128/SHAKE256 sponge states.

#[cfg(feature = "zeroize")]
use zeroize::Zeroize;

pub(crate) const SHAKE128_RATE: usize = 168;
pub(crate) const SHAKE256_RATE: usize = 136;

/// Keccak-f[1600] round constants (24 rounds).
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

/// Keccak-f[1600] 24-round scalar permutation (register-resident, 2-round unrolled).
#[inline]
pub(crate) fn keccak_f1600_x1(state: &mut [u64; 25]) {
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
        // Round 0
        let mut bca = aba ^ aga ^ aka ^ ama ^ asa;
        let mut bce = abe ^ age ^ ake ^ ame ^ ase;
        let mut bci = abi ^ agi ^ aki ^ ami ^ asi;
        let mut bco = abo ^ ago ^ ako ^ amo ^ aso;
        let mut bcu = abu ^ agu ^ aku ^ amu ^ asu;

        let mut da = bcu ^ bce.rotate_left(1);
        let mut de = bca ^ bci.rotate_left(1);
        let mut di = bce ^ bco.rotate_left(1);
        let mut do_ = bci ^ bcu.rotate_left(1);
        let mut du = bco ^ bca.rotate_left(1);

        aba ^= da;
        bca = aba;
        age ^= de;
        let bce2 = age.rotate_left(44);
        aki ^= di;
        let bci2 = aki.rotate_left(43);
        amo ^= do_;
        let bco2 = amo.rotate_left(21);
        asu ^= du;
        let bcu2 = asu.rotate_left(14);
        let eba = bca ^ (!bce2 & bci2) ^ RC[round];
        let ebe = bce2 ^ (!bci2 & bco2);
        let ebi = bci2 ^ (!bco2 & bcu2);
        let ebo = bco2 ^ (!bcu2 & bca);
        let ebu = bcu2 ^ (!bca & bce2);

        abo ^= do_;
        bca = abo.rotate_left(28);
        agu ^= du;
        let bce2 = agu.rotate_left(20);
        aka ^= da;
        let bci2 = aka.rotate_left(3);
        ame ^= de;
        let bco2 = ame.rotate_left(45);
        asi ^= di;
        let bcu2 = asi.rotate_left(61);
        let ega = bca ^ (!bce2 & bci2);
        let ege = bce2 ^ (!bci2 & bco2);
        let egi = bci2 ^ (!bco2 & bcu2);
        let ego = bco2 ^ (!bcu2 & bca);
        let egu = bcu2 ^ (!bca & bce2);

        abe ^= de;
        bca = abe.rotate_left(1);
        agi ^= di;
        let bce2 = agi.rotate_left(6);
        ako ^= do_;
        let bci2 = ako.rotate_left(25);
        amu ^= du;
        let bco2 = amu.rotate_left(8);
        asa ^= da;
        let bcu2 = asa.rotate_left(18);
        let eka = bca ^ (!bce2 & bci2);
        let eke = bce2 ^ (!bci2 & bco2);
        let eki = bci2 ^ (!bco2 & bcu2);
        let eko = bco2 ^ (!bcu2 & bca);
        let eku = bcu2 ^ (!bca & bce2);

        abu ^= du;
        bca = abu.rotate_left(27);
        aga ^= da;
        let bce2 = aga.rotate_left(36);
        ake ^= de;
        let bci2 = ake.rotate_left(10);
        ami ^= di;
        let bco2 = ami.rotate_left(15);
        aso ^= do_;
        let bcu2 = aso.rotate_left(56);
        let ema = bca ^ (!bce2 & bci2);
        let eme = bce2 ^ (!bci2 & bco2);
        let emi = bci2 ^ (!bco2 & bcu2);
        let emo = bco2 ^ (!bcu2 & bca);
        let emu = bcu2 ^ (!bca & bce2);

        abi ^= di;
        bca = abi.rotate_left(62);
        ago ^= do_;
        let bce2 = ago.rotate_left(55);
        aku ^= du;
        let bci2 = aku.rotate_left(39);
        ama ^= da;
        let bco2 = ama.rotate_left(41);
        ase ^= de;
        let bcu2 = ase.rotate_left(2);
        let esa = bca ^ (!bce2 & bci2);
        let ese = bce2 ^ (!bci2 & bco2);
        let esi = bci2 ^ (!bco2 & bcu2);
        let eso = bco2 ^ (!bcu2 & bca);
        let esu = bcu2 ^ (!bca & bce2);

        // Round 1
        bca = eba ^ ega ^ eka ^ ema ^ esa;
        bce = ebe ^ ege ^ eke ^ eme ^ ese;
        bci = ebi ^ egi ^ eki ^ emi ^ esi;
        bco = ebo ^ ego ^ eko ^ emo ^ eso;
        bcu = ebu ^ egu ^ eku ^ emu ^ esu;

        da = bcu ^ bce.rotate_left(1);
        de = bca ^ bci.rotate_left(1);
        di = bce ^ bco.rotate_left(1);
        do_ = bci ^ bcu.rotate_left(1);
        du = bco ^ bca.rotate_left(1);

        let eba2 = eba ^ da;
        bca = eba2;
        let bce2 = (ege ^ de).rotate_left(44);
        let bci2 = (eki ^ di).rotate_left(43);
        let bco2 = (emo ^ do_).rotate_left(21);
        let bcu2 = (esu ^ du).rotate_left(14);
        aba = bca ^ (!bce2 & bci2) ^ RC[round + 1];
        abe = bce2 ^ (!bci2 & bco2);
        abi = bci2 ^ (!bco2 & bcu2);
        abo = bco2 ^ (!bcu2 & bca);
        abu = bcu2 ^ (!bca & bce2);

        bca = (ebo ^ do_).rotate_left(28);
        let bce2 = (egu ^ du).rotate_left(20);
        let bci2 = (eka ^ da).rotate_left(3);
        let bco2 = (eme ^ de).rotate_left(45);
        let bcu2 = (esi ^ di).rotate_left(61);
        aga = bca ^ (!bce2 & bci2);
        age = bce2 ^ (!bci2 & bco2);
        agi = bci2 ^ (!bco2 & bcu2);
        ago = bco2 ^ (!bcu2 & bca);
        agu = bcu2 ^ (!bca & bce2);

        bca = (ebe ^ de).rotate_left(1);
        let bce2 = (egi ^ di).rotate_left(6);
        let bci2 = (eko ^ do_).rotate_left(25);
        let bco2 = (emu ^ du).rotate_left(8);
        let bcu2 = (esa ^ da).rotate_left(18);
        aka = bca ^ (!bce2 & bci2);
        ake = bce2 ^ (!bci2 & bco2);
        aki = bci2 ^ (!bco2 & bcu2);
        ako = bco2 ^ (!bcu2 & bca);
        aku = bcu2 ^ (!bca & bce2);

        bca = (ebu ^ du).rotate_left(27);
        let bce2 = (ega ^ da).rotate_left(36);
        let bci2 = (eke ^ de).rotate_left(10);
        let bco2 = (emi ^ di).rotate_left(15);
        let bcu2 = (eso ^ do_).rotate_left(56);
        ama = bca ^ (!bce2 & bci2);
        ame = bce2 ^ (!bci2 & bco2);
        ami = bci2 ^ (!bco2 & bcu2);
        amo = bco2 ^ (!bcu2 & bca);
        amu = bcu2 ^ (!bca & bce2);

        bca = (ebi ^ di).rotate_left(62);
        let bce2 = (ego ^ do_).rotate_left(55);
        let bci2 = (eku ^ du).rotate_left(39);
        let bco2 = (ema ^ da).rotate_left(41);
        let bcu2 = (ese ^ de).rotate_left(2);
        asa = bca ^ (!bce2 & bci2);
        ase = bce2 ^ (!bci2 & bco2);
        asi = bci2 ^ (!bco2 & bcu2);
        aso = bco2 ^ (!bcu2 & bca);
        asu = bcu2 ^ (!bca & bce2);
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
        // Fill partial word/block if pos != 0
        if self.pos > 0 {
            let take = data.len().min(RATE - self.pos);
            let mut idx = 0usize;
            while idx < take {
                let p = self.pos + idx;
                self.s[p / 8] ^= (data[idx] as u64) << ((p % 8) * 8);
                idx += 1;
            }
            self.pos += take;
            data = &data[take..];
            if self.pos == RATE {
                keccak_f1600_x1(&mut self.s);
                self.pos = 0;
            }
        }

        // Full rate blocks
        while data.len() >= RATE {
            let (block, rest) = data.split_at(RATE);
            let words = RATE / 8;
            for i in 0..words {
                let w = u64::from_le_bytes([
                    block[8 * i],
                    block[8 * i + 1],
                    block[8 * i + 2],
                    block[8 * i + 3],
                    block[8 * i + 4],
                    block[8 * i + 5],
                    block[8 * i + 6],
                    block[8 * i + 7],
                ]);
                self.s[i] ^= w;
            }
            keccak_f1600_x1(&mut self.s);
            data = rest;
        }

        // Remainder
        if !data.is_empty() {
            let full_words = data.len() / 8;
            for i in 0..full_words {
                let w = u64::from_le_bytes([
                    data[8 * i],
                    data[8 * i + 1],
                    data[8 * i + 2],
                    data[8 * i + 3],
                    data[8 * i + 4],
                    data[8 * i + 5],
                    data[8 * i + 6],
                    data[8 * i + 7],
                ]);
                self.s[i] ^= w;
            }
            let tail_start = full_words * 8;
            for (j, &b) in data[tail_start..].iter().enumerate() {
                self.s[full_words] ^= (b as u64) << (j * 8);
            }
            self.pos = data.len();
        }
    }

    /// Apply SHAKE domain separator (`0x1F`) and final `0x80` bit, and permute.
    #[inline]
    pub(crate) fn finalize(&mut self) {
        self.s[self.pos / 8] ^= 0x1Fu64 << ((self.pos % 8) * 8);
        self.s[RATE / 8 - 1] ^= 1u64 << 63;
        keccak_f1600_x1(&mut self.s);
        self.pos = 0;
    }

    /// Squeeze `out.len()` bytes (call only after `finalize`).
    #[inline]
    pub(crate) fn squeeze(&mut self, mut out: &mut [u8]) {
        if self.pos > 0 {
            let take = out.len().min(RATE - self.pos);
            let mut idx = 0usize;
            while idx < take {
                let p = self.pos + idx;
                out[idx] = (self.s[p / 8] >> ((p % 8) * 8)) as u8;
                idx += 1;
            }
            self.pos += take;
            out = &mut out[take..];
            if self.pos == RATE && !out.is_empty() {
                keccak_f1600_x1(&mut self.s);
                self.pos = 0;
            }
        }

        while out.len() >= RATE {
            let (block, rest) = out.split_at_mut(RATE);
            let words = RATE / 8;
            for i in 0..words {
                block[8 * i..8 * i + 8].copy_from_slice(&self.s[i].to_le_bytes());
            }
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
            let full_words = out.len() / 8;
            for i in 0..full_words {
                out[8 * i..8 * i + 8].copy_from_slice(&self.s[i].to_le_bytes());
            }
            let tail_start = full_words * 8;
            if tail_start < out.len() {
                let bytes = self.s[full_words].to_le_bytes();
                let rem = out.len() - tail_start;
                out[tail_start..].copy_from_slice(&bytes[..rem]);
            }
            self.pos = out.len();
        }
    }

    /// Squeeze one full rate block into `out`.
    #[inline]
    pub(crate) fn squeeze_block(&mut self, out: &mut [u8; RATE]) {
        debug_assert_eq!(self.pos, 0);
        let words = RATE / 8;
        for i in 0..words {
            out[8 * i..8 * i + 8].copy_from_slice(&self.s[i].to_le_bytes());
        }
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
        st.s[i] = u64::from_le_bytes([
            rho[8 * i],
            rho[8 * i + 1],
            rho[8 * i + 2],
            rho[8 * i + 3],
            rho[8 * i + 4],
            rho[8 * i + 5],
            rho[8 * i + 6],
            rho[8 * i + 7],
        ]);
    }
    st.s[4] = (s as u64) | ((r as u64) << 8) | (0x1Fu64 << 16);
    st.s[SHAKE128_RATE / 8 - 1] = 1u64 << 63;
    keccak_f1600_x1(&mut st.s);
    for b in 0..BLOCKS {
        let base = b * SHAKE128_RATE;
        for i in 0..(SHAKE128_RATE / 8) {
            out[base + 8 * i..base + 8 * i + 8].copy_from_slice(&st.s[i].to_le_bytes());
        }
        keccak_f1600_x1(&mut st.s);
    }
    st.pos = 0;
    st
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
        st.s[i] = u64::from_le_bytes([
            rhop[8 * i],
            rhop[8 * i + 1],
            rhop[8 * i + 2],
            rhop[8 * i + 3],
            rhop[8 * i + 4],
            rhop[8 * i + 5],
            rhop[8 * i + 6],
            rhop[8 * i + 7],
        ]);
    }
    st.s[8] = (nonce as u64) | (0x1Fu64 << 16);
    st.s[SHAKE256_RATE / 8 - 1] = 1u64 << 63;
    keccak_f1600_x1(&mut st.s);
    for b in 0..BLOCKS {
        let base = b * SHAKE256_RATE;
        for i in 0..(SHAKE256_RATE / 8) {
            out[base + 8 * i..base + 8 * i + 8].copy_from_slice(&st.s[i].to_le_bytes());
        }
        keccak_f1600_x1(&mut st.s);
    }
    st.pos = 0;
    st
}
