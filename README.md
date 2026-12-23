# `fast-ml-dsa`

High-performance, zero-allocation, pure-Rust implementation of **FIPS 204 ML-DSA** (formerly CRYSTALS-Dilithium), with the `ml-dsa` v0.1.3 API apart from [two missing trait impls](#ml-dsa-v013-compatible-api).

## Highlights

- **Pure Rust, `#![no_std]`**: Zero C or external assembly FFI.
- **Safe scalar core**: `#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]`. Disabling the `simd` feature produces a 100% safe scalar implementation behind an isolated `src/simd/scalar.rs` seam suitable for formal verification tooling (Kani, Verus, hax). Note that standard FIPS 204 rejection sampling, `SampleInBall`, hint packing, and the signing abort loop are data-dependent (see [Security](#security)).
- **Runtime-dispatched `core::arch` SIMD**:
  - `x86_64` **AVX-512** (`avx512f`, `avx512vl`, `avx512dq`, `avx512bw`): 16-lane register-resident NTT/InvNTT across all 8 layers, branch-free `decompose`/`power2round`/`chknorm` and `make_hint` predicate, `vpcompressd` rejection sampling, and 8-way `vpternlogq` + `vprolq` Keccak-f[1600].
  - `x86_64` **AVX2**: 8-lane register-resident NTT/InvNTT, polynomial, rejection-sampling (`rej_uniform`, `rej_eta2`, `rej_eta4`), and bit-packing kernels (zero `vpgatherdd`), plus 4-way Keccak-f[1600].
  - `aarch64` **NEON**: complete backend including NTT/InvNTT, polynomial kernels, 2-way Keccak-f[1600], and its own differential test (`neon_matches_scalar_bit_for_bit`); verified under `qemu-aarch64` emulation (not yet executed on physical ARM hardware — see [Verification Scope](#verification-scope)).
  - Dispatched automatically at runtime via `cpufeatures` — no `-C target-cpu=native` required.
- **Zero heap allocations**: Flat `#[repr(C, align(64))]` inline storage across keys, signatures, and scratch buffers. Eliminates duplicate unpacked `s1`/`s2`/`t0` and `A_hat` clones, and fits inside a 512 KB thread stack in `--release` builds (1 MiB at `opt-level = 0` debug) across keygen, `SigningKey::generate`, signing, verification, `try_from_expanded`, and PKCS#8 decoding.
- **Division-free arithmetic**: `0 div`/`idiv` instructions across release builds (with and without `simd`). Uses Montgomery/Barrett reductions, branch-free `decompose`, `power2round`, `chknorm`, and `make_hint` predicate; see [Security](#security) for what is constant-time vs. variable-time by design.
- **Streaming zero-allocation cold verification**: `VerifyingKey::verify_encoded` and `verify_encoded_mu` verify directly from wire bytes without ever storing the `K × L` matrix `A_hat`, batching `ExpandA` across rows in full groups of 8 (2 Keccak-x8 calls for ML-DSA-44, 4 for ML-DSA-65, 7 for ML-DSA-87).

## Quickstart

### `ml-dsa` v0.1.3 Compatible API

Most code written for `ml-dsa` v0.1.3 compiles unchanged. The exception is code that needs either of these on `SigningKey`, such as generic certificate builders:

- `AsRef<VerifyingKey<P>>`
- `signature::KeypairRef`

Both must return a reference to a `VerifyingKey`, and `SigningKey` does not store one, so that it does not hold `A_hat` twice. Call `verifying_key()` instead, which returns the key by value.

```rust
use fast_ml_dsa::{
    Keypair, MlDsa65, Seed, SigningKey, VerifyingKey,
    signature::{Signer, Verifier},
};

let seed = Seed::from([0x42u8; 32]);
let sk = SigningKey::<MlDsa65>::from_seed(&seed);
let vk: VerifyingKey<MlDsa65> = sk.verifying_key();

// Note: Signer::try_sign / sign is deterministic with an empty context.
// For FIPS 204-recommended hedged signing, use ExpandedSigningKey::sign_randomized
// or the RandomizedSigner trait (see Security section below).
let sig = sk.sign(b"hello fips 204");
assert!(vk.verify(b"hello fips 204", &sig).is_ok());
```

### Zero-Allocation Streaming / One-Shot APIs

```rust
use fast_ml_dsa::{B32, MlDsa65, Seed, SigningKey, VerifyingKey};

let seed = Seed::from([0x42u8; 32]);
let pk_bytes = SigningKey::<MlDsa65>::from_seed(&seed).verifying_key_encoded();
let sig_bytes =
    SigningKey::<MlDsa65>::sign_from_seed(&seed, b"message", b"context", &B32::default())
        .unwrap();

// Cold verification directly from wire bytes without expanding/storing A_hat:
assert!(VerifyingKey::<MlDsa65>::verify_encoded(
    &pk_bytes,
    b"message",
    b"context",
    &sig_bytes,
));
```

## Feature Flags & MSRV

| Feature | Default | Description |
|---|---|---|
| `simd` | Yes | Enables runtime-dispatched pure-Rust `core::arch` SIMD via `cpufeatures` (on `x86_64`). Disable for `#![forbid(unsafe_code)]`. |
| `alloc` | Yes | Enables `alloc`-backed trait integrations (`hybrid-array/alloc`, `pkcs8?/alloc`, `signature/alloc`, `zeroize?/alloc`). Core algorithms never allocate. |
| `getrandom` | Yes | Enables OS-CSPRNG helpers (`common/getrandom`, implies `rand_core`). |
| `pkcs8` | Yes | Enables PKCS#8 / SPKI key encoding and decoding matching `ml-dsa` v0.1.3 (32-byte `seed` form only; RFC 9881 `expandedKey` and `both` forms are rejected). |
| `zeroize` | Yes\* | Zeroizes secret key material, Keccak sponge states, and temporary sampling/signing buffers on drop/exit (including panic-safe `Zeroizing` drop guards). |
| `rand_core` | No (via `getrandom`) | Enables `Generate` and randomized signing with caller-supplied RNGs. |

\* `zeroize` is **enabled by default** (it was opt-in at earlier audited commit `1d5e2b4`; see [Security](#security)).

- **MSRV**: Rust **1.89** (required for stabilized AVX-512 intrinsics such as `_mm512_ternarylogic_epi64` and `_mm512_rol_epi64` under `simd`).
- **`wasm32-unknown-unknown`**: `getrandom` 0.4 requires its `wasm_js` feature on `wasm32-unknown-unknown`. Unless you enable `getrandom`'s `wasm_js` backend, build with `--no-default-features --features simd,alloc,pkcs8,zeroize,rand_core`.

## Benchmarks

All ratios below are `other / fast` (>1.00× means `fast-ml-dsa` is faster).

> **Note:** The multi-host comparison tables below (`Intel Core i7-9750H`, `Google Colab Broadwell`, and `Zen 5`) were measured at commit `1d5e2b4`, when `zeroize` was opt-in (off by default). The table immediately below compares the current build with default features (`zeroize` **on**) vs. without `zeroize`.

### Current Build: Default Features (`zeroize` On) vs. Without `zeroize` (Zen 5 AVX-512)

Measured back-to-back on an `AMD Ryzen 9 9950X3D` (Windows, portable default dispatch, no `target-cpu=native`, median µs; the machine was not otherwise idle, so small run-to-run variance applies; the redundant `scrub_stack` helper was removed in this release):

| Level | Operation | Default (`zeroize` on) | Without `zeroize` | `fast` vs `ml-dsa 0.1.3` | `fast` vs `libcrux 0.0.13` |
|---|---|---:|---:|---:|---:|
| ML-DSA-44 | `keygen_from_seed` | **10.99 µs** | 12.31 µs | 5.92× | 1.74× |
| ML-DSA-44 | `keygen_encoded` | **12.37 µs** | 14.06 µs | 7.04× | 1.55× |
| ML-DSA-44 | `sign_cold_expanded` | **28.69 µs** | 32.76 µs | 14.20× | 2.27× |
| ML-DSA-44 | `verify_cold_stream` | **8.91 µs** | 9.37 µs | 7.79× | 2.57× |
| ML-DSA-65 | `keygen_from_seed` | **14.51 µs** | 13.87 µs | 7.75× | 2.41× |
| ML-DSA-65 | `keygen_encoded` | **16.62 µs** | 14.72 µs | 7.97× | 2.10× |
| ML-DSA-65 | `sign_cold_expanded` | **37.79 µs** | 32.81 µs | 15.48× | 2.33× |
| ML-DSA-65 | `verify_cold_stream` | **13.80 µs** | 14.33 µs | 7.92× | 2.89× |
| ML-DSA-87 | `keygen_from_seed` | **27.15 µs** | 25.22 µs | 5.88× | 2.16× |
| ML-DSA-87 | `keygen_encoded` | **29.49 µs** | 28.28 µs | 6.53× | 1.99× |
| ML-DSA-87 | `sign_cold_expanded` | **45.50 µs** | 39.92 µs | 15.47× | 2.63× |
| ML-DSA-87 | `verify_cold_stream` | **21.48 µs** | 21.39 µs | 7.62× | 2.92× |

*(Before removing the redundant `scrub_stack` helper at `a8c5cb6`, `keygen_from_seed` measured ~30–60% slower with `zeroize` on than off.)*

### Historical Multi-Host Comparison (Commit `1d5e2b4`, `zeroize` Off)

All 4 engines (`fast-ml-dsa`, PQCA `mldsa-native v2.1.0`, `libcrux-ml-dsa 0.0.13`, and `ml-dsa 0.1.3`) passed **64/64 byte-for-byte parity** on `pk`, `sk`, deterministic `sig`, and verification across ML-DSA-44, ML-DSA-65, and ML-DSA-87 on both Linux hosts.

### Bare-Metal Linux AVX2: Intel Core i7-9750H (Coffee Lake, `taskset -c 0`)

Zero-steal bare-metal benchmark of commit `1d5e2b4` pinned to CPU 0 (`Intel Core i7-9750H @ 2.60GHz`, AVX2/FMA/BMI1/BMI2, no AVX-512, Linux `7.0.0-48-generic`, `rustc 1.99.1`, `gcc 15.2.0`, median µs).

#### Native Release (`RUSTFLAGS="-C target-cpu=native"`, `taskset -c 0`)

| Level | Operation | `fast-ml-dsa` | `mldsa-native v2.1.0` | `fast` vs `native` | `libcrux 0.0.13` | `fast` vs `libcrux` | `ml-dsa 0.1.3` | `fast` vs `ml-dsa` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ML-DSA-44 | `keygen_from_seed` | **27.09 µs** | 21.86 µs | 0.81× | 25.56 µs | 0.94× | 78.85 µs | 2.91× |
| ML-DSA-44 | `keygen_encoded` | **32.59 µs** | 21.86 µs | 0.67× | 25.56 µs | 0.78× | 102.40 µs | 3.14× |
| ML-DSA-44 | `sign_cold_expanded` | **72.83 µs** | 70.87 µs | 0.97× | 83.81 µs | 1.15× | 337.53 µs | 4.63× |
| ML-DSA-44 | `verify_cold_wire` | **24.15 µs** | 24.24 µs | **1.00×** | 27.58 µs | 1.14× | 77.66 µs | 3.22× |
| ML-DSA-65 | `keygen_from_seed` | **40.65 µs** | 38.69 µs | 0.95× | 43.28 µs | 1.06× | 143.78 µs | 3.54× |
| ML-DSA-65 | `keygen_encoded` | **50.18 µs** | 38.69 µs | 0.77× | 43.28 µs | 0.86× | 183.96 µs | 3.67× |
| ML-DSA-65 | `sign_cold_expanded` | **111.38 µs** | 107.18 µs | 0.96× | 130.22 µs | 1.17× | 520.84 µs | 4.68× |
| ML-DSA-65 | `verify_cold_wire` | **45.08 µs** | 39.33 µs | 0.87× | 43.41 µs | 0.96× | 124.85 µs | 2.77× |
| ML-DSA-87 | `keygen_from_seed` | **69.53 µs** | 62.33 µs | 0.90× | 70.53 µs | 1.01× | 211.98 µs | 3.05× |
| ML-DSA-87 | `keygen_encoded` | **80.78 µs** | 62.33 µs | 0.77× | 70.53 µs | 0.87× | 267.71 µs | 3.31× |
| ML-DSA-87 | `sign_cold_expanded` | **147.21 µs** | 127.97 µs | 0.87× | 173.15 µs | 1.18× | 644.57 µs | 4.38× |
| ML-DSA-87 | `verify_cold_wire` | **63.74 µs** | 56.75 µs | 0.89× | 68.00 µs | 1.07× | 197.48 µs | 3.10× |

#### Portable Release (runtime AVX2 dispatch, `-march=x86-64`, `taskset -c 0`)

| Level | Operation | `fast-ml-dsa` | `mldsa-native v2.1.0` | `fast` vs `native` | `libcrux 0.0.13` | `fast` vs `libcrux` | `ml-dsa 0.1.3` | `fast` vs `ml-dsa` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ML-DSA-44 | `keygen_from_seed` | **31.46 µs** | 22.42 µs | 0.71× | 35.07 µs | 1.11× | 97.26 µs | 3.09× |
| ML-DSA-44 | `sign_cold_expanded` | **75.62 µs** | 73.77 µs | 0.98× | 106.06 µs | 1.40× | 426.24 µs | 5.64× |
| ML-DSA-44 | `verify_cold_wire` | **27.15 µs** | 23.35 µs | 0.86× | 39.53 µs | 1.46× | 92.49 µs | 3.41× |
| ML-DSA-65 | `keygen_from_seed` | **48.49 µs** | 39.42 µs | 0.81× | 64.96 µs | 1.34× | 180.58 µs | 3.72× |
| ML-DSA-65 | `sign_cold_expanded` | **117.75 µs** | 107.05 µs | 0.91× | 162.87 µs | 1.38× | 644.07 µs | 5.47× |
| ML-DSA-65 | `verify_cold_wire` | **42.79 µs** | 40.70 µs | 0.95× | 64.73 µs | 1.51× | 145.60 µs | 3.40× |
| ML-DSA-87 | `keygen_from_seed` | **82.01 µs** | 62.43 µs | 0.76× | 103.06 µs | 1.26× | 257.47 µs | 3.14× |
| ML-DSA-87 | `sign_cold_expanded` | **141.31 µs** | 128.19 µs | 0.91× | 216.83 µs | 1.53× | 804.49 µs | 5.69× |
| ML-DSA-87 | `verify_cold_wire` | **68.64 µs** | 57.43 µs | 0.84× | 102.16 µs | 1.49× | 234.40 µs | 3.41× |

In portable runtime-dispatch mode on bare-metal Coffee Lake AVX2, `fast-ml-dsa` beats `libcrux-ml-dsa 0.0.13` across **every cold op by 1.11×–1.53×** and `ml-dsa 0.1.3` by **3.09×–7.44×**.

### Cloud Linux AVX2: Google Colab Broadwell (`Intel Xeon @ 2.20GHz`)

Uncontended native-release (`-C target-cpu=native`) 4-engine highlights on commit `1d5e2b4` (Linux `6.6.159+`, `rustc 1.100.1`, `gcc 13.3.0`; rows tagged `vCPU steal` in the shared VM run are omitted here):

| Level | Operation | `fast-ml-dsa` | `mldsa-native v2.1.0` | `fast` vs `native` | `libcrux 0.0.13` | `fast` vs `libcrux` | `ml-dsa 0.1.3` | `fast` vs `ml-dsa` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ML-DSA-44 | `sign_cold_expanded` | **112.14 µs** | 110.63 µs | 0.99× | 130.93 µs | 1.17× | 524.92 µs | 4.68× |
| ML-DSA-44 | `verify_cold_wire` | **38.29 µs** | 37.97 µs | 0.99× | 42.19 µs | 1.10× | 119.35 µs | 3.12× |
| ML-DSA-65 | `keygen_from_seed` | **64.50 µs** | 62.19 µs | 0.96× | 68.08 µs | 1.06× | 225.64 µs | 3.50× |
| ML-DSA-65 | `sign_cold_expanded` | **175.40 µs** | 166.81 µs | 0.95× | 198.32 µs | 1.13× | 791.19 µs | 4.51× |
| ML-DSA-87 | `sign_cold_expanded` | **214.52 µs** | 215.08 µs | **1.00×** | 265.43 µs | 1.24× | 990.01 µs | 4.61× |
| ML-DSA-87 | `verify_cold_wire` | **106.47 µs** | 93.40 µs | 0.88× | 107.06 µs | 1.01× | 309.01 µs | 2.90× |

### Zen 5 AVX-512 (`AMD Ryzen 9 9950X3D`, Windows, `rustc 1.100.0`)

Measured using [`benches/compare.rs`](benches/compare.rs) over the same 64-message deterministic corpus profiled in [`baseline-prof/BASELINE_PROFILE.md`](baseline-prof/BASELINE_PROFILE.md) (median µs; shared workstation with moderate background load; all three crates measured back-to-back in the same binary).

#### Portable Build (default features, zero `RUSTFLAGS`, runtime AVX-512 dispatch)

| Operation | ML-DSA-44 (`fast` / `ml-dsa` / `libcrux`) | ML-DSA-65 (`fast` / `ml-dsa` / `libcrux`) | ML-DSA-87 (`fast` / `ml-dsa` / `libcrux`) |
|---|---|---|---|
| `keygen_from_seed` | **19.52 µs** / 118.45 µs (6.07×) / 37.25 µs (1.91×) | **18.18 µs** / 150.00 µs (8.25×) / 47.01 µs (2.59×) | **36.68 µs** / 236.69 µs (6.45×) / 64.06 µs (1.75×) |
| `keygen_encoded` | **19.15 µs** / 114.20 µs (5.96×) / 37.25 µs (1.95×) | **21.43 µs** / 174.82 µs (8.16×) / 47.01 µs (2.19×) | **35.33 µs** / 224.25 µs (6.35×) / 64.06 µs (1.81×) |
| `sign_warm` (64-avg) | **37.10 µs** / 439.96 µs (11.86×) | **37.92 µs** / 712.32 µs (18.78×) | **51.02 µs** / 669.62 µs (13.13×) |
| `sign_cold_expanded` | **38.93 µs** / 467.97 µs (12.02×) / 71.53 µs (1.84×) | **59.02 µs** / 803.55 µs (13.61×) / 116.99 µs (1.98×) | **51.84 µs** / 855.03 µs (16.49×) / 148.65 µs (2.87×) |
| `verify_warm` (64-avg) | **6.02 µs** / 42.53 µs (7.07×) | **9.12 µs** / 60.23 µs (6.60×) | **6.44 µs** / 68.30 µs (10.60×) |
| `verify_cold_stream` | **14.42 µs** / 93.35 µs (6.47×) / 29.26 µs (2.03×) | **21.10 µs** / 166.02 µs (7.87×) / 50.41 µs (2.39×) | **26.36 µs** / 176.08 µs (6.68×) / 65.56 µs (2.49×) |
| `vk_decode` | **8.27 µs** / 47.37 µs (5.73×) | **11.71 µs** / 56.48 µs (4.82×) | **27.05 µs** / 146.71 µs (5.42×) |
| `sig_encode` | **0.02 µs** / 7.14 µs (371.5×) | **0.02 µs** / 8.40 µs (410.4×) | **0.03 µs** / 12.40 µs (400.1×) |
| `sig_decode` | **0.42 µs** / 10.18 µs (24.4×) | **0.44 µs** / 11.16 µs (25.3×) | **0.59 µs** / 15.48 µs (26.1×) |
| `round_trip` (64-avg) | **60.23 µs** / 555.43 µs (9.22×) | **56.54 µs** / 725.79 µs (12.84×) | **70.42 µs** / 868.97 µs (12.34×) |

#### Native Build (`-C target-cpu=native`)

| Operation | ML-DSA-44 (`fast` / `ml-dsa` / `libcrux`) | ML-DSA-65 (`fast` / `ml-dsa` / `libcrux`) | ML-DSA-87 (`fast` / `ml-dsa` / `libcrux`) |
|---|---|---|---|
| `keygen_from_seed` | **10.10 µs** / 84.17 µs (8.33×) / 11.34 µs (1.12×) | **16.81 µs** / 165.50 µs (9.85×) / 21.22 µs (1.26×) | **30.35 µs** / 277.58 µs (9.15×) / 41.58 µs (1.37×) |
| `keygen_encoded` | **12.11 µs** / 94.22 µs (7.78×) / 11.34 µs (0.94×) | **18.33 µs** / 182.91 µs (9.98×) / 21.22 µs (1.16×) | **30.14 µs** / 240.92 µs (7.99×) / 41.58 µs (1.38×) |
| `sign_warm` (64-avg) | **24.32 µs** / 300.84 µs (12.37×) | **35.23 µs** / 533.84 µs (15.15×) | **34.18 µs** / 567.41 µs (16.60×) |
| `sign_cold_expanded` | **32.62 µs** / 403.54 µs (12.37×) / 49.48 µs (1.52×) | **40.86 µs** / 565.17 µs (13.83×) / 73.90 µs (1.81×) | **52.22 µs** / 738.15 µs (14.13×) / 100.74 µs (1.93×) |
| `verify_warm` (64-avg) | **3.90 µs** / 24.88 µs (6.38×) | **5.36 µs** / 38.98 µs (7.27×) | **8.22 µs** / 68.39 µs (8.33×) |
| `verify_cold_stream` | **10.31 µs** / 100.78 µs (9.78×) / 20.12 µs (1.95×) | **18.65 µs** / 147.10 µs (7.89×) / 30.19 µs (1.62×) | **30.85 µs** / 258.45 µs (8.38×) / 44.61 µs (1.45×) |
| `vk_decode` | **7.66 µs** / 57.61 µs (7.52×) | **13.59 µs** / 101.98 µs (7.50×) | **25.06 µs** / 176.21 µs (7.03×) |
| `sig_encode` | **0.02 µs** / 8.28 µs (451.6×) | **0.03 µs** / 11.72 µs (405.1×) | **0.03 µs** / 12.34 µs (381.1×) |
| `sig_decode` | **0.50 µs** / 10.38 µs (20.8×) | **0.59 µs** / 14.01 µs (23.7×) | **0.55 µs** / 15.36 µs (27.9×) |
| `round_trip` (64-avg) | **54.55 µs** / 521.56 µs (9.56×) | **67.09 µs** / 711.87 µs (10.61×) | **72.74 µs** / 1071.07 µs (14.73×) |

> **Note on `sig_encode` and `libcrux` comparisons:** `fast_ml_dsa::Signature` stores canonical packed wire bytes directly, so `Signature::encode()` copies those bytes while packing cost is paid during signing (reflected in `sign_warm` and `round_trip`), whereas `ml-dsa 0.1.3` packs polynomials on `encode()`. In `libcrux-ml-dsa 0.0.13`, `MLDSA*KeyPair` stores raw wire-encoded keys (not a pre-expanded `A_hat`), so `libcrux`'s `generate_key_pair`, `sign`, and `verify` perform the same cold wire work as `keygen_encoded`, `sign_cold_expanded`, and `verify_cold_stream`.

### Heap Allocations (`examples/alloc_check.rs`)

| Operation | `ml-dsa` v0.1.3 (44 / 65 / 87) | `fast-ml-dsa` (44 / 65 / 87) |
|---|---|---|
| `SigningKey::from_seed` | 12 / 16 / 20 allocs (66–179 KB) | **0 / 0 / 0 allocs** |
| `VerifyingKey::decode` | 6 / 8 / 10 allocs (25–74 KB) | **0 / 0 / 0 allocs** |
| `sign_deterministic` | ~2 allocs (5–9 KB) | **0 / 0 / 0 allocs** |
| `Signature::decode` | 2 allocs (5–9 KB) | **0 / 0 / 0 allocs** |
| `verify_with_context` / `verify_encoded` | 0 | **0 / 0 / 0 allocs** |

## Security

To report a security vulnerability privately, see [`SECURITY.md`](SECURITY.md).

### Timing Behavior (Constant-Time vs. Variable-Time by Design)

What source review and release assembly inspection confirmed:
- Zero `div`/`idiv` instructions on any path (Montgomery and Barrett arithmetic throughout).
- Branch-free `decompose`, `power2round`, `chknorm`, and `make_hint` predicate. In `0.1.0`, rustc added a secret-dependent branch to the scalar ML-DSA-44 `decompose` on x86-64 at `opt-level = 1`, `"s"`, and `"z"`; `0.1.1` fixes both `decompose_88` and `decompose_32`, and CI now checks the generated assembly.
- No secret-indexed memory access in the NTT, InvNTT, or pointwise kernels.
- Constant-time key and challenge equality comparisons via `ctutils::CtEq`.
- Redacted `Debug` output for secret keys.

What is **variable-time by design** (standard FIPS 204 Fiat-Shamir-with-Aborts, as in the reference implementation):
- Number of signing rejection-sampling iterations.
- Rejection samplers (`rej_uniform`, `rej_eta2`, `rej_eta4`): the scalar path branches per candidate; the AVX2 path indexes a lookup table by the accept mask; the AVX-512 path uses `vpcompressd` with loop iteration count proportional to rejection count.
- `SampleInBall` and sparse hint-index compaction (`make_hint` appends indices conditionally).
- Early exits between rejection checks on rejected signing iterations.

An independent AI review of `0.1.0` ran Valgrind secret-tracking on AVX2 (`opt-level = 3`) and scalar (`opt-level = 1`, `2`, `3`, `"s"`, and `"z"`), finding only the variable-time steps above plus the `decompose_88` branch fixed in `0.1.1`. AVX-512 was not run under Valgrind, no statistical timing test (`dudect`) has been run against this crate yet, and physical side channels (power, EM, fault injection) are out of scope.

### Secret Wiping (`zeroize`)

`zeroize` is **enabled by default** and wipes:
- Key structs (`SigningKey`, `ExpandedSigningKey`) in place on drop, including `xi`, `K`, `s1_hat`, `s2_hat`, `t0_hat`, `rho`, and `tr`.
- Keccak sponge states and temporary signing/sampling/PKCS#8 buffers via in-place `Zeroizing` drop guards (no `drop(guard)` moves) and panic-safe cleanup (`SeedWipeGuard`).
- Dead stack frames at **`opt-level = 1`, `2`, `3`, and `"s"`** via flat-return construction in never-inlined constructors (including `SigningKey::clone`), direct transpose/word stores and `#[inline(never)]` zero-state Keccak register-spill scrubs (fixing `0.1.0` `ExpandMask` fragments across AVX-512, AVX2, and scalar), verified at **full 16-byte density** plus **8-byte raw `ExpandMask` chunks** by `tests/zeroize_stack.rs` (22 operations × 3 parameter sets = **66/66 clean**, including `SigningKey::clone`, `try_generate_from_rng` with both ZST and non-ZST errors, `sign_randomized` with `rnd` checking, `rho''_internal`, signing masks `y`, full 5-block raw `ExpandMask` output, `*_into`, and post-scan input/output deallocation, guarded by 3 positive controls) on Windows (**Rust 1.100** across AVX-512, forced AVX2, and forced scalar at `opt-level = 1`, `2`, `3`, and `"s"`, plus **Rust 1.92** at `opt-level = 3`); the prior 63/63 pre-publication check also passed on x86-64 Linux (Rust 1.89 and 1.100) and aarch64 QEMU. CI enforces `opt-level = 1`, `2`, `3`, and `"s"` on stable, and `opt-level = 3` on Rust 1.89. Whether a dead copy is left depends on compiler code generation, so this is a tested property of those compiler versions, not a language guarantee.

**Profile-dependent limits & caveats:**
- **`opt-level = "z"`:** by-value `to_expanded()` and `generate_keypair_encoded()` leave `K` and a full encoded private key on the stack (152–308 16-byte chunks). The caller-buffer variants (`ExpandedSigningKey::to_expanded_into`, `SigningKey::generate_keypair_encoded_into`) eliminate the full copy and `K`, but still leave 8–11 residual 16-byte chunks at `opt-level = "z"`; `from_seed`, `try_generate_from_rng`, and `from_pkcs8_der` leave 2–3 chunks on all three parameter sets.
- **Debug builds (`opt-level = 0`):** leave **whole private-key copies** on the stack due to unoptimized compiler temporaries.
- As with any Rust crate, `zeroize` cannot guarantee clearing of caller-saved CPU/SIMD registers (`zmm`, `ymm`, `v`) or heap memory owned by callers.

### Deterministic vs. Hedged Signing

Like upstream `ml-dsa` v0.1.3, `Signer::try_sign` (and `sign`) signs **deterministically** with an empty context string. **FIPS 204 recommends the hedged (randomized) variant as the default** because deterministic signing is more exposed to fault attacks. Prefer:
- `ExpandedSigningKey::sign_randomized`
- `ExpandedSigningKey::sign_mu_randomized`
- the `RandomizedSigner` / `RandomizedMultipartSigner` / `RandomizedDigestSigner` traits

### Nonce Exhaustion Panics

The infallible signing methods `ExpandedSigningKey::sign_internal` and `ExpandedSigningKey::sign_mu_deterministic` panic (`expect`) if rejection sampling exhausts the `u16` nonce space. Although the probability is negligible for honest signing, callers that require strictly non-panicking APIs should use the fallible variants (`sign_deterministic`, `sign_randomized`, `sign_mu_randomized`).

### Stack Usage & Bare-Metal Targets

Keys, expanded matrices, and signing/verification scratch buffers live entirely on the stack (zero heap allocations). Approximate inline struct payloads (excluding alignment padding; each `Poly` is 1 KB):
- **ML-DSA-44:** `ExpandedSigningKey` ~28 KB, `VerifyingKey` ~21.4 KB
- **ML-DSA-65:** `ExpandedSigningKey` ~47 KB, `VerifyingKey` ~38.0 KB
- **ML-DSA-87:** `ExpandedSigningKey` ~79 KB, `VerifyingKey` ~66.7 KB

`tests/stack.rs` verifies that `SigningKey::from_seed`, `SigningKey::generate`, `sign_deterministic`, `verify_encoded`, `VerifyingKey::decode` + `verify_with_context`, `ExpandedSigningKey::try_from_expanded`, `SigningKey::from_pkcs8_der`, and `ExpandedSigningKey::from_pkcs8_der` each fit inside a **512 KB** thread stack in `--release` builds (measured ≤208 KB on Windows and Linux) and **1 MiB** at `opt-level = 0` debug (measured up to 752 KB for ML-DSA-87 `SigningKey::generate` on Linux) across ML-DSA-44, 65, and 87. **Warning:** on bare-metal or embedded targets without stack guard pages, a stack overflow corrupts memory silently — size task stacks conservatively and avoid keeping multiple key structs live on the same frame.

### Expanded Signing Key Validation

FIPS 204 deprecates expanded private keys in favor of 32-byte seeds. (At earlier audited revision `1d5e2b4`, `ExpandedSigningKey::from_expanded` skipped `[-η, η]` range checking.) Current behavior:
- `ExpandedSigningKey::try_from_expanded` validates every `s1` and `s2` coefficient without early exit and returns `Err` on out-of-range inputs. Consistent with `ml-dsa` v0.1.3, it does not verify that `tr` or `t0` are consistent with `s1` and `s2`; treat expanded keys as trusted input only (or verify against `verifying_key()`).
- Deprecated `ExpandedSigningKey::from_expanded` calls `try_from_expanded` and panics on invalid input, matching `ml-dsa` v0.1.3.

### Audit Status

Three internal source review and dynamic testing rounds (`Claude Mythos 5.2`) have been completed, at `1d5e2b4` (Round 1), `aca8b7e` (Round 2), and `a8c5cb6` (Round 3), followed by remediation of Round 3 findings (`R3-1`–`R3-7`) and a pre-publication check at `8c4f1b6`:
- **No exploitable cryptographic vulnerability** was found in any round. All Round 1 blockers (`P-1`–`P-3`) and Round 2 findings (`N-1`–`N-9`) were confirmed closed in Round 3.
- **5,012 NIST ACVP and Wycheproof checks** passed (0 failures, 0 skipped, including all 6 malformed `from_expanded` keys rejected) across 7 configurations: AVX-512, forced AVX2, and forced scalar on Windows; x86-64 Linux; NEON, forced scalar, and no-`simd` on aarch64 under QEMU. That audit harness is not published; `tests/official_vectors.rs` runs the official vectors reproducibly and in CI.
- **480,000 + 6 × 30,000** mutated signature/key/message/context checks and **144,000 + 6 × 36,000** mutated PKCS#8/SPKI DER checks showed zero unauthorized accepts and zero panics, agreeing 100% with `ml-dsa` v0.1.3 and `libcrux-ml-dsa` v0.0.13.
- **2,403 RNG keygen parity checks** per configuration (6 configs) matched `ml-dsa` v0.1.3 draw-for-draw (same bytes drawn, seed, public key, and RNG state).
- Guard-page bounds testing on AVX2 and AVX-512 kernels passed with zero faults and bit-for-bit equality against scalar.
- **0 `div`/`idiv` instructions** in the library (with and without `simd`) and in the fully instantiated `alloc_check` binary (default, forced scalar, and without `simd`).
- **MSRV Rust 1.89** checked on `x86_64` Linux (`cargo check --all-features`, `--no-default-features`, `--all-targets`, and the release test suite); CI checks `--all-features` and `--no-default-features` and runs the dead-stack residue test on Rust 1.89.
- **Round 3 remediation fixes** replaced the large-frame probe in `tests/zeroize_stack.rs` with a lossless tiny-frame pointer copier + doubled canary so x86-64 Linux passes (`R3-1`), built `SigningKey::clone` in place (`R3-2`), removed the redundant `scrub_stack` helper and exposed `generate_keypair_encoded_into` / `to_expanded_into` (`R3-3`), added `SigningKey::generate` and raised debug stack tests to 1 MiB (`R3-4`), upgraded `tests/zeroize_stack.rs` to full 16-byte density across 21 operations × 3 levels = **63/63 clean** on Windows and x86-64 Linux at `opt-level = 1`, `2`, `3`, and `"s"` (`R3-5`), corrected README wiping/MSRV/benchmark docs (`R3-6`), and silenced forced-scalar dead-code warnings (`R3-7`).
- **Pre-publication check fixes** corrected a quickstart example that did not compile (README examples now run as doctests), removed a private-key copy that `SigningKey::clone` still left on the stack when built with Rust 1.89–1.91, and extended `tests/zeroize_stack.rs` to scan the stack frame the library returns into, which it previously missed.
- **Independent AI audit of `v0.1.0` (`326da43`)** reported 0 Critical, 0 High, 0 Medium, 4 Low (`L1`–`L4`), and 7 Informational findings, with no cryptographic or FIPS 204 deviations. All 4 Low findings are fixed in `0.1.1`: `L1` (`black_box` shift mask in scalar `decompose_88`/`decompose_32` + CI assembly check), `L2` (exhaustive field-level `wipe_tests` + `y`/raw `ExpandMask`/`rho''_internal` scanning in `tests/zeroize_stack.rs`), `L3` (documented missing `AsRef<VerifyingKey<P>>` and `signature::KeypairRef`), and `L4` (eliminated dead-stack `ExpandMask` fragments across AVX-512, AVX2, and scalar via `transpose_store_8x8_u64`, `last_words` zeroizing, direct byte stores, and `#[inline(never)]` zero-state Keccak register-spill scrubs, verified at 8-byte granularity). Informational items (`try_from_expanded` trust note, seed-only PKCS#8 note, boundary `eta=2`/`eta=4` and `ctx.len() == 256` tests, `--locked` in CI, corrected NTT/`reduce32` bound comments, and `.gitattributes` LF normalization) are also addressed in `0.1.1`.

**Disclaimer:** These reviews were performed by a single AI reviewer (with two independent second readings of the SIMD and Keccak code in Round 1). They are **not a formal proof and not a substitute for an independent external human cryptographic audit**.

### Attribution

The public API surface, parameter traits, and `src/pkcs8.rs` are adapted from the RustCrypto [`ml-dsa`](https://github.com/RustCrypto/signatures/tree/master/ml-dsa) crate (dual-licensed `Apache-2.0 OR MIT`, Copyright 2024 Trail of Bits; Copyright 2024–2026 RustCrypto Developers).

## Verification Scope

- **Unit & Exhaustive Tests (`src/lib.rs`)**:
  - Exhaustive `0..Q` verification of `power2round` and `decompose` (`gamma2 = (q-1)/32` and `(q-1)/88`).
  - 256-basis NTT / InvNTT identity and adversarial boundary tests.
  - Packing round-trips and Keccak-f[1600] / SHAKE128 / SHAKE256 parity against the `shake` crate.
  - Bit-for-bit differential parity: `avx512 == scalar`, `avx2 == scalar`, and `neon == scalar`.
  - Randomized differential tests (`src/simd_differential_tests.rs`, x86-64): every AVX2 and AVX-512 kernel against the scalar reference on random and boundary inputs (including random buffer lengths and fill levels for the rejection samplers), the batched Keccak wrappers against the scalar sponge, and the scalar sponge against the `shake` crate with random absorb/squeeze chunking. `FAST_ML_DSA_FUZZ_ITERS` sets the iteration count (default 2000).
  - Direct tests of the `ExpandA` and `ExpandS` fallback samplers (`src/sampling.rs`) against an independent SHAKE stream.
- **Integration Tests (`tests/`)**:
  - `parity.rs`: 64 vectors × 3 parameter sets matching `ml-dsa 0.1.3` and `libcrux-ml-dsa 0.0.13` byte-for-byte.
  - `vectors_and_mutations.rs`: deterministic cross-engine vectors (external, internal, external-`mu`), structured signature/key/message/context mutations (`z` boundary checks and 12 hint corruption classes), and mutated PKCS#8/SPKI DER tests matching `ml-dsa 0.1.3`.
  - `differential_volume.rs`: 500 random keys per parameter set by default (random message and context lengths; deterministic, hedged, and internal signing) matching `ml-dsa 0.1.3` and `libcrux-ml-dsa 0.0.13` byte-for-byte, pinned and scanned ML-DSA-65 seeds that take the `eta = 4` `ExpandS` fallback (third SHAKE256 block), and single-bit flips of every signature bit. `FAST_ML_DSA_VOLUME` sets the key count; debug builds and non-x86-64 targets (emulated in CI) use reduced defaults.
  - `miri_e2e.rs`: minimal keygen/sign/verify path sized for Miri (`RUSTFLAGS="-C target-feature=+avx2" cargo +nightly miri test --all-features --test miri_e2e`).
  - `kat.rs`, `key_cache.rs`, `pkcs8.rs`, `proptests.rs`.
  - `stack.rs`: passes inside a 512 KB thread stack in `--release` and 1 MiB at `opt-level = 0` debug (covering `from_seed`, `generate`, signing, cold/warm verify, `try_from_expanded`, and PKCS#8 decoding).
  - `zeroize_stack.rs`: full-density 16-byte + 8-byte raw `ExpandMask` dead-stack residue scan using a lossless tiny-frame pointer copier, heap-held inputs and outputs dropped only after scanning, lexical in-place drops (zero `unsafe` in the drop path), `rnd`, `rho''_internal`, `y`, full 5-block raw `ExpandMask`, and non-ZST-error `try_generate_from_rng` coverage, and three positive controls (including caller-frame and unpadded callee-top canaries) across 22 operations × 3 parameter sets (**66/66 clean** on Windows with Rust 1.100 across AVX-512, forced AVX2, and forced scalar at `opt-level = 1`, `2`, `3`, and `"s"`, plus Rust 1.92 at `opt-level = 3`; prior 63/63 pre-publication check passed on x86-64 Linux with Rust 1.89 and 1.100 and aarch64 QEMU). Plus exhaustive field-level `wipe_tests` in `src/signing.rs` checking `SignScratch`, `ExpandedSigningKey`, and `SigningKey` are zeroed on drop.
- **Assembly Audit**: Release builds of the fully instantiated `alloc_check` example and the release `libfast_ml_dsa*.rlib` archives (covering non-generic `#[target_feature]` objects, both with and without `simd`) verified with `objdump`/`llvm-objdump` to contain **0 `div`/`idiv` instructions**, **0** AVX2 `vpgather` instructions (AVX-512 `vpgatherdd` uses constant public byte offsets only), and **0** ZMM spills or `memcpy` calls in `ntt_avx512`, `inv_ntt_{tomont,std}_avx512`, and `pack_{z18,z20,w1_6}_avx512`.
- **Zero-Allocation Audit**: `cargo run --release --example alloc_check` verified `allocs=0 reallocs=0` on all 11 operations across ML-DSA-44, 65, and 87.
- **`aarch64` NEON Status**: Complete (NTT/InvNTT, polynomial kernels, 2-way Keccak-f[1600], differential test) and verified under **`qemu-aarch64` emulation** (full test suite with NEON, scalar, and `--no-default-features`, `alloc_check`, and audit vector/mutation suites). **Not yet executed on physical ARM hardware.**
  - `official_vectors.rs`: all 1,753 official vectors vendored in [`tests/vectors/`](tests/vectors/README.md) (615 NIST ACVP, 1,138 Wycheproof), including HashML-DSA pre-hash, hedged, external-`mu`, and malformed-key cases. Each vector is checked through several API paths (18,861 checks with all features), none may be skipped, and the files are pinned by SHA-256. The vectors and this test are in the Git repository only, not in the crates.io package.
- **Kani**: All **9/9 Kani harnesses** in `src/lib.rs` (including real `montgomery_reduce` and `fqmul_precomp` over all `ZETAS`, `F_MONT`, and `F_STD`) are verified under Kani 0.68.0 (CBMC 6.11.0) in Linux Docker and wired into Linux CI.

## Commands

```powershell
cargo test --release --all-features
cargo test --no-default-features
cargo test --release --all-features --test vectors_and_mutations
cargo test --release --all-features --test official_vectors
cargo run --release --example alloc_check
cargo bench --bench compare
```

## License

Licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))

at your option.
