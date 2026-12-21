//! Specialized fixed-width bit-packing and unpacking for FIPS 204 ML-DSA.
//!
//! Operates directly on byte slices with zero intermediate polynomial allocations
//! or `hybrid-array` flattening/concatenation overhead.

use crate::poly::Poly;

/// Pack `t1` polynomial (256 coeffs in `[0, 1023]`) into 320 bytes (10 bits/coeff).
#[inline]
pub(crate) fn pack_t1(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 320);
    let a = &p.0;
    for i in 0..64 {
        let c0 = a[4 * i] as u32;
        let c1 = a[4 * i + 1] as u32;
        let c2 = a[4 * i + 2] as u32;
        let c3 = a[4 * i + 3] as u32;
        let o = 5 * i;
        out[o] = c0 as u8;
        out[o + 1] = ((c0 >> 8) | (c1 << 2)) as u8;
        out[o + 2] = ((c1 >> 6) | (c2 << 4)) as u8;
        out[o + 3] = ((c2 >> 4) | (c3 << 6)) as u8;
        out[o + 4] = (c3 >> 2) as u8;
    }
}

/// Unpack `t1` polynomial (320 bytes) into 256 coeffs in `[0, 1023]`.
#[cfg(test)]
#[inline]
pub(crate) fn unpack_t1(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 320);
    let a = &mut out.0;
    for i in 0..64 {
        let b = 5 * i;
        let b0 = bytes[b] as i32;
        let b1 = bytes[b + 1] as i32;
        let b2 = bytes[b + 2] as i32;
        let b3 = bytes[b + 3] as i32;
        let b4 = bytes[b + 4] as i32;
        a[4 * i] = (b0 | (b1 << 8)) & 0x3FF;
        a[4 * i + 1] = ((b1 >> 2) | (b2 << 6)) & 0x3FF;
        a[4 * i + 2] = ((b2 >> 4) | (b3 << 4)) & 0x3FF;
        a[4 * i + 3] = ((b3 >> 6) | (b4 << 2)) & 0x3FF;
    }
}

/// Unpack `t1` polynomial directly shifted left by `d = 13` (`t1[i] << 13`).
#[inline]
pub(crate) fn unpack_t1_shiftl13_scalar(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 320);
    let a = &mut out.0;
    for i in 0..64 {
        let b = 5 * i;
        let b0 = bytes[b] as i32;
        let b1 = bytes[b + 1] as i32;
        let b2 = bytes[b + 2] as i32;
        let b3 = bytes[b + 3] as i32;
        let b4 = bytes[b + 4] as i32;
        a[4 * i] = ((b0 | (b1 << 8)) & 0x3FF) << 13;
        a[4 * i + 1] = (((b1 >> 2) | (b2 << 6)) & 0x3FF) << 13;
        a[4 * i + 2] = (((b2 >> 4) | (b3 << 4)) & 0x3FF) << 13;
        a[4 * i + 3] = (((b3 >> 6) | (b4 << 2)) & 0x3FF) << 13;
    }
}

/// Pack `t0` polynomial (256 centered coeffs in `[-(2^12 - 1), 2^12]`) into 416 bytes (13 bits/coeff).
#[inline]
pub(crate) fn pack_t0(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 416);
    const HALF: i32 = 1 << 12;
    let a = &p.0;
    for i in 0..32 {
        let t0 = (HALF - a[8 * i]) as u32;
        let t1 = (HALF - a[8 * i + 1]) as u32;
        let t2 = (HALF - a[8 * i + 2]) as u32;
        let t3 = (HALF - a[8 * i + 3]) as u32;
        let t4 = (HALF - a[8 * i + 4]) as u32;
        let t5 = (HALF - a[8 * i + 5]) as u32;
        let t6 = (HALF - a[8 * i + 6]) as u32;
        let t7 = (HALF - a[8 * i + 7]) as u32;
        let o = 13 * i;
        out[o] = t0 as u8;
        out[o + 1] = ((t0 >> 8) | (t1 << 5)) as u8;
        out[o + 2] = (t1 >> 3) as u8;
        out[o + 3] = ((t1 >> 11) | (t2 << 2)) as u8;
        out[o + 4] = ((t2 >> 6) | (t3 << 7)) as u8;
        out[o + 5] = (t3 >> 1) as u8;
        out[o + 6] = ((t3 >> 9) | (t4 << 4)) as u8;
        out[o + 7] = (t4 >> 4) as u8;
        out[o + 8] = ((t4 >> 12) | (t5 << 1)) as u8;
        out[o + 9] = ((t5 >> 7) | (t6 << 6)) as u8;
        out[o + 10] = (t6 >> 2) as u8;
        out[o + 11] = ((t6 >> 10) | (t7 << 3)) as u8;
        out[o + 12] = (t7 >> 5) as u8;
    }
}

/// Unpack `t0` polynomial (416 bytes) into 256 centered coeffs in `[-(2^12 - 1), 2^12]`.
#[inline]
pub(crate) fn unpack_t0(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 416);
    const HALF: i32 = 1 << 12;
    let a = &mut out.0;
    for i in 0..32 {
        let b = 13 * i;
        let r0 = bytes[b] as i32;
        let r1 = bytes[b + 1] as i32;
        let r2 = bytes[b + 2] as i32;
        let r3 = bytes[b + 3] as i32;
        let r4 = bytes[b + 4] as i32;
        let r5 = bytes[b + 5] as i32;
        let r6 = bytes[b + 6] as i32;
        let r7 = bytes[b + 7] as i32;
        let r8 = bytes[b + 8] as i32;
        let r9 = bytes[b + 9] as i32;
        let r10 = bytes[b + 10] as i32;
        let r11 = bytes[b + 11] as i32;
        let r12 = bytes[b + 12] as i32;

        a[8 * i] = HALF - ((r0 | (r1 << 8)) & 0x1FFF);
        a[8 * i + 1] = HALF - (((r1 >> 5) | (r2 << 3) | (r3 << 11)) & 0x1FFF);
        a[8 * i + 2] = HALF - (((r3 >> 2) | (r4 << 6)) & 0x1FFF);
        a[8 * i + 3] = HALF - (((r4 >> 7) | (r5 << 1) | (r6 << 9)) & 0x1FFF);
        a[8 * i + 4] = HALF - (((r6 >> 4) | (r7 << 4) | (r8 << 12)) & 0x1FFF);
        a[8 * i + 5] = HALF - (((r8 >> 1) | (r9 << 7)) & 0x1FFF);
        a[8 * i + 6] = HALF - (((r9 >> 6) | (r10 << 2) | (r11 << 10)) & 0x1FFF);
        a[8 * i + 7] = HALF - (((r11 >> 3) | (r12 << 5)) & 0x1FFF);
    }
}

/// Pack `s1`/`s2` polynomial with `eta = 2` (256 coeffs in `[-2, 2]`) into 96 bytes (3 bits/coeff).
#[inline]
pub(crate) fn pack_eta2(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 96);
    let a = &p.0;
    for i in 0..32 {
        let t0 = (2 - a[8 * i]) as u8;
        let t1 = (2 - a[8 * i + 1]) as u8;
        let t2 = (2 - a[8 * i + 2]) as u8;
        let t3 = (2 - a[8 * i + 3]) as u8;
        let t4 = (2 - a[8 * i + 4]) as u8;
        let t5 = (2 - a[8 * i + 5]) as u8;
        let t6 = (2 - a[8 * i + 6]) as u8;
        let t7 = (2 - a[8 * i + 7]) as u8;
        let o = 3 * i;
        out[o] = t0 | (t1 << 3) | (t2 << 6);
        out[o + 1] = (t2 >> 2) | (t3 << 1) | (t4 << 4) | (t5 << 7);
        out[o + 2] = (t5 >> 1) | (t6 << 2) | (t7 << 5);
    }
}

/// Unpack `s1`/`s2` polynomial with `eta = 2` (96 bytes) into 256 centered coeffs in `[-2, 2]`.
#[cfg(test)]
#[inline]
pub(crate) fn unpack_eta2(bytes: &[u8], out: &mut Poly) {
    let _ = unpack_eta2_checked(bytes, out);
}

/// Constant-time checked unpack for `eta = 2` (96 bytes -> 256 coeffs in `[-2, 2]`).
///
/// Always decodes all 256 3-bit values without early exit and returns `0` iff every
/// coefficient lies in `[-2, 2]` (i.e. raw value in `0..=4`), or nonzero otherwise.
#[inline]
pub(crate) fn unpack_eta2_checked(bytes: &[u8], out: &mut Poly) -> u32 {
    debug_assert_eq!(bytes.len(), 96);
    let a = &mut out.0;
    let mut bad = 0u32;
    for i in 0..32 {
        let b = 3 * i;
        let r0 = bytes[b] as i32;
        let r1 = bytes[b + 1] as i32;
        let r2 = bytes[b + 2] as i32;
        let vs = [
            r0 & 7,
            (r0 >> 3) & 7,
            ((r0 >> 6) | (r1 << 2)) & 7,
            (r1 >> 1) & 7,
            (r1 >> 4) & 7,
            ((r1 >> 7) | (r2 << 1)) & 7,
            (r2 >> 2) & 7,
            (r2 >> 5) & 7,
        ];
        for (j, &v) in vs.iter().enumerate() {
            bad |= (4i32.wrapping_sub(v) >> 31) as u32;
            a[8 * i + j] = 2 - v;
        }
    }
    bad
}

/// Pack `s1`/`s2` polynomial with `eta = 4` (256 coeffs in `[-4, 4]`) into 128 bytes (4 bits/coeff).
#[inline]
pub(crate) fn pack_eta4(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 128);
    let a = &p.0;
    for i in 0..128 {
        let t0 = (4 - a[2 * i]) as u8;
        let t1 = (4 - a[2 * i + 1]) as u8;
        out[i] = t0 | (t1 << 4);
    }
}

/// Unpack `s1`/`s2` polynomial with `eta = 4` (128 bytes) into 256 centered coeffs in `[-4, 4]`.
#[cfg(test)]
#[inline]
pub(crate) fn unpack_eta4(bytes: &[u8], out: &mut Poly) {
    let _ = unpack_eta4_checked(bytes, out);
}

/// Constant-time checked unpack for `eta = 4` (128 bytes -> 256 coeffs in `[-4, 4]`).
///
/// Always decodes all 256 4-bit nibbles without early exit and returns `0` iff every
/// coefficient lies in `[-4, 4]` (i.e. raw nibble in `0..=8`), or nonzero otherwise.
#[inline]
pub(crate) fn unpack_eta4_checked(bytes: &[u8], out: &mut Poly) -> u32 {
    debug_assert_eq!(bytes.len(), 128);
    let a = &mut out.0;
    let mut bad = 0u32;
    for i in 0..128 {
        let b = bytes[i] as i32;
        let v0 = b & 0x0F;
        let v1 = b >> 4;
        bad |= (8i32.wrapping_sub(v0) >> 31) as u32;
        bad |= (8i32.wrapping_sub(v1) >> 31) as u32;
        a[2 * i] = 4 - v0;
        a[2 * i + 1] = 4 - v1;
    }
    bad
}

/// Pack `z` polynomial with `gamma1 = 2^17` (576 bytes, 18 bits/coeff) from centered coeffs.
#[inline]
pub(crate) fn pack_z18_scalar(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 576);
    const G1: i32 = 1 << 17;
    let a = &p.0;
    for i in 0..64 {
        let t0 = (G1 - a[4 * i]) as u32;
        let t1 = (G1 - a[4 * i + 1]) as u32;
        let t2 = (G1 - a[4 * i + 2]) as u32;
        let t3 = (G1 - a[4 * i + 3]) as u32;
        let o = 9 * i;
        out[o] = t0 as u8;
        out[o + 1] = (t0 >> 8) as u8;
        out[o + 2] = ((t0 >> 16) | (t1 << 2)) as u8;
        out[o + 3] = (t1 >> 6) as u8;
        out[o + 4] = ((t1 >> 14) | (t2 << 4)) as u8;
        out[o + 5] = (t2 >> 4) as u8;
        out[o + 6] = ((t2 >> 12) | (t3 << 6)) as u8;
        out[o + 7] = (t3 >> 2) as u8;
        out[o + 8] = (t3 >> 10) as u8;
    }
}

/// Unpack `z` / `y` polynomial with `gamma1 = 2^17` (576 bytes, 18 bits/coeff) into centered coeffs.
#[inline]
pub(crate) fn unpack_z18_scalar(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 576);
    const G1: i32 = 1 << 17;
    const MASK: i32 = 0x3_FFFF;
    let a = &mut out.0;
    for i in 0..64 {
        let b = 9 * i;
        let r0 = bytes[b] as i32;
        let r1 = bytes[b + 1] as i32;
        let r2 = bytes[b + 2] as i32;
        let r3 = bytes[b + 3] as i32;
        let r4 = bytes[b + 4] as i32;
        let r5 = bytes[b + 5] as i32;
        let r6 = bytes[b + 6] as i32;
        let r7 = bytes[b + 7] as i32;
        let r8 = bytes[b + 8] as i32;
        a[4 * i] = G1 - ((r0 | (r1 << 8) | (r2 << 16)) & MASK);
        a[4 * i + 1] = G1 - (((r2 >> 2) | (r3 << 6) | (r4 << 14)) & MASK);
        a[4 * i + 2] = G1 - (((r4 >> 4) | (r5 << 4) | (r6 << 12)) & MASK);
        a[4 * i + 3] = G1 - (((r6 >> 6) | (r7 << 2) | (r8 << 10)) & MASK);
    }
}

/// Pack `z` polynomial with `gamma1 = 2^19` (640 bytes, 20 bits/coeff) from centered coeffs.
#[inline]
pub(crate) fn pack_z20_scalar(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 640);
    const G1: i32 = 1 << 19;
    let a = &p.0;
    for i in 0..64 {
        let t0 = (G1 - a[4 * i]) as u32;
        let t1 = (G1 - a[4 * i + 1]) as u32;
        let t2 = (G1 - a[4 * i + 2]) as u32;
        let t3 = (G1 - a[4 * i + 3]) as u32;
        let o = 10 * i;
        out[o] = t0 as u8;
        out[o + 1] = (t0 >> 8) as u8;
        out[o + 2] = ((t0 >> 16) | (t1 << 4)) as u8;
        out[o + 3] = (t1 >> 4) as u8;
        out[o + 4] = (t1 >> 12) as u8;
        out[o + 5] = t2 as u8;
        out[o + 6] = (t2 >> 8) as u8;
        out[o + 7] = ((t2 >> 16) | (t3 << 4)) as u8;
        out[o + 8] = (t3 >> 4) as u8;
        out[o + 9] = (t3 >> 12) as u8;
    }
}

/// Unpack `z` / `y` polynomial with `gamma1 = 2^19` (640 bytes, 20 bits/coeff) into centered coeffs.
#[inline]
pub(crate) fn unpack_z20_scalar(bytes: &[u8], out: &mut Poly) {
    debug_assert_eq!(bytes.len(), 640);
    const G1: i32 = 1 << 19;
    const MASK: i32 = 0xF_FFFF;
    let a = &mut out.0;
    for i in 0..64 {
        let b = 10 * i;
        let r0 = bytes[b] as i32;
        let r1 = bytes[b + 1] as i32;
        let r2 = bytes[b + 2] as i32;
        let r3 = bytes[b + 3] as i32;
        let r4 = bytes[b + 4] as i32;
        let r5 = bytes[b + 5] as i32;
        let r6 = bytes[b + 6] as i32;
        let r7 = bytes[b + 7] as i32;
        let r8 = bytes[b + 8] as i32;
        let r9 = bytes[b + 9] as i32;
        a[4 * i] = G1 - ((r0 | (r1 << 8) | (r2 << 16)) & MASK);
        a[4 * i + 1] = G1 - (((r2 >> 4) | (r3 << 4) | (r4 << 12)) & MASK);
        a[4 * i + 2] = G1 - ((r5 | (r6 << 8) | (r7 << 16)) & MASK);
        a[4 * i + 3] = G1 - (((r7 >> 4) | (r8 << 4) | (r9 << 12)) & MASK);
    }
}

/// Pack `w1` polynomial for `gamma2 = (q - 1) / 32` (4 bits/coeff -> 128 bytes).
#[inline]
pub(crate) fn pack_w1_4_scalar(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 128);
    let a = &p.0;
    for i in 0..128 {
        out[i] = (a[2 * i] | (a[2 * i + 1] << 4)) as u8;
    }
}

/// Pack `w1` polynomial for `gamma2 = (q - 1) / 88` (6 bits/coeff -> 192 bytes).
#[inline]
pub(crate) fn pack_w1_6_scalar(p: &Poly, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 192);
    let a = &p.0;
    for i in 0..64 {
        let c0 = a[4 * i] as u8;
        let c1 = a[4 * i + 1] as u8;
        let c2 = a[4 * i + 2] as u8;
        let c3 = a[4 * i + 3] as u8;
        let o = 3 * i;
        out[o] = c0 | (c1 << 6);
        out[o + 1] = (c1 >> 2) | (c2 << 4);
        out[o + 2] = (c2 >> 4) | (c3 << 2);
    }
}

/// Strictly validate packed FIPS 204 hint bytes (Algorithm 21 `HintBitUnpack`).
/// `hint_bytes` has length `omega + k`.
#[inline]
pub(crate) fn validate_hint_bytes(hint_bytes: &[u8], k: usize, omega: usize) -> bool {
    debug_assert_eq!(hint_bytes.len(), omega + k);
    let (indices, cuts) = hint_bytes.split_at(omega);
    let mut start = 0usize;
    for &cut_u8 in cuts {
        let end = cut_u8 as usize;
        if end < start || end > omega {
            return false;
        }
        // Indices within each polynomial must be strictly increasing.
        let slice = &indices[start..end];
        for w in slice.windows(2) {
            if w[0] >= w[1] {
                return false;
            }
        }
        start = end;
    }
    // Unused trailing index bytes must be zero.
    indices[start..].iter().all(|&b| b == 0)
}
