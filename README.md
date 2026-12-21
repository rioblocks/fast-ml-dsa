# `fast-ml-dsa`

High-performance, zero-allocation, pure-Rust implementation of **FIPS 204 ML-DSA** (formerly CRYSTALS-Dilithium), drop-in compatible with `ml-dsa` v0.1.3.

## Highlights

- **Pure Rust, `#![no_std]`**: Zero C or external assembly FFI.
- **Safe scalar core**: `#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]`. Disabling the `simd` feature produces a 100% safe, branchless scalar implementation behind an isolated `src/simd/scalar.rs` seam suitable for formal verification tooling (Kani, Verus, hax).
- **Runtime-dispatched `core::arch` SIMD**:
  - `x86_64` **AVX-512** (`avx512f`, `avx512vl`, `avx512dq`, `avx512bw`): 16-lane register-resident NTT/InvNTT across all 8 layers, branchless `decompose`/`make_hint`/`use_hint`/`power2round`/`chknorm`, `vpcompressd` rejection sampling, and 8-way `vpternlogq` + `vprolq` Keccak-f[1600].
  - `x86_64` **AVX2**: 8-lane NTT/InvNTT and polynomial kernels plus 4-way Keccak-f[1600].
  - `aarch64` **NEON**: 2-way Keccak-f[1600] and partial polynomial kernels (see [Verification Scope](#verification-scope)).
  - Dispatched automatically at runtime via `cpufeatures` — no `-C target-cpu=native` required.
- **Zero heap allocations**: Flat `#[repr(C, align(64))]` inline storage across keys, signatures, and scratch buffers. Eliminates duplicate unpacked `s1`/`s2`/`t0` and `A_hat` clones, and fits inside a 512 KB thread stack even at `opt-level = 0`.
- **Constant-time arithmetic on secret paths**: Zero `div`/`idiv` instructions in the compiled release library. Uses Barrett/Montgomery reductions, branchless `decompose`, `power2round`, and 3-comparison `make_hint`, paired with standard FIPS 204 early-reject on `||z||_∞ >= γ₁ - β`.
- **Streaming zero-allocation cold verification**: `VerifyingKey::verify_encoded` and `verify_encoded_mu` verify directly from wire bytes without ever storing the `K × L` matrix `A_hat`, batching `ExpandA` across rows in full groups of 8 (2 Keccak-x8 calls for ML-DSA-44, 4 for ML-DSA-65, 7 for ML-DSA-87).

## Quickstart

### Drop-in `ml-dsa` v0.1.3 API

```rust
use fast_ml_dsa::{
    Keypair, MlDsa65, Seed, SigningKey, VerifyingKey,
    signature::{Signer, Verifier},
};

let seed = Seed::from([0x42u8; 32]);
let sk = SigningKey::<MlDsa65>::from_seed(&seed);
let vk: VerifyingKey<MlDsa65> = sk.verifying_key();

let sig = sk.sign(b"hello fips 204");
assert!(vk.verify(b"hello fips 204", &sig).is_ok());
```

### Zero-Allocation Streaming / One-Shot APIs

```rust
use fast_ml_dsa::{MlDsa65, Seed, SigningKey, VerifyingKey};

let seed = Seed::from([0x42u8; 32]);
let (pk_bytes, _sk) = SigningKey::<MlDsa65>::generate_keypair_encoded(&seed);
let sig = _sk.expanded_key().sign_deterministic(b"message", b"context").unwrap();
let sig_bytes = sig.encode();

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
| `simd` | Yes | Enables runtime-dispatched pure-Rust `core::arch` SIMD via `cpufeatures`. Disable for `#![forbid(unsafe_code)]`. |
| `alloc` | Yes | Enables `alloc`-backed trait integrations (`hybrid-array/alloc`, `pkcs8?/alloc`, `signature/alloc`). Core algorithms never allocate. |
| `getrandom` | Yes | Enables OS-CSPRNG helpers (`common/getrandom`, implies `rand_core`). |
| `pkcs8` | Yes | Enables PKCS#8 / SPKI key encoding and decoding matching `ml-dsa` v0.1.3. |
| `rand_core` | No (via `getrandom`) | Enables `Generate` and randomized signing with caller-supplied RNGs. |
| `zeroize` | No | Zeroizes secret key material and temporary sampling buffers on drop/exit. |

- **MSRV**: Rust **1.89** (required for stabilized AVX-512 intrinsics such as `_mm512_ternarylogic_epi64` and `_mm512_rol_epi64` under `simd`).

## Benchmarks

Measured on **AMD Ryzen 9 9950X3D** (Zen 5, AVX-512F/VL/DQ/BW, Windows, `rustc 1.100.0`) using [`benches/compare.rs`](benches/compare.rs) over the same 64-message deterministic corpus profiled in [`baseline-prof/BASELINE_PROFILE.md`](baseline-prof/BASELINE_PROFILE.md) (median latency in microseconds).

> Note: Benchmark runs were executed on a shared workstation with moderate background load; all three crates (`fast-ml-dsa`, `ml-dsa 0.1.3`, `libcrux-ml-dsa 0.0.13`) were measured back-to-back inside the same binary.

### Portable Build (default features, zero `RUSTFLAGS`, runtime AVX-512 dispatch)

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

### Native Build (`-C target-cpu=native`)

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

### Safe Scalar-Only Build (`--no-default-features --features getrandom`, `#![forbid(unsafe_code)]`)

*(Captured prior to the `expand_a_mul_acc_sub` row-straddling Keccak batching update.)*

| Operation | ML-DSA-44 (`fast` vs `ml-dsa`) | ML-DSA-65 (`fast` vs `ml-dsa`) | ML-DSA-87 (`fast` vs `ml-dsa`) |
|---|---|---|---|
| `keygen_from_seed` | 144.66 µs / 136.44 µs (0.94×) | 146.01 µs / 184.51 µs (1.26×) | 280.62 µs / 362.43 µs (1.29×) |
| `sign_warm` (64-avg) | 256.50 µs / 477.30 µs (1.86×) | 328.68 µs / 629.97 µs (1.92×) | 374.04 µs / 675.57 µs (1.81×) |
| `verify_warm` (64-avg) | 21.03 µs / 33.23 µs (1.58×) | 50.04 µs / 83.26 µs (1.66×) | 37.55 µs / 76.71 µs (2.04×) |
| `verify_cold_stream` | 48.54 µs / 71.19 µs (1.47×) | 142.48 µs / 203.79 µs (1.43×) | 190.33 µs / 293.61 µs (1.54×) |
| `sig_encode` | 0.02 µs / 7.55 µs (363.6×) | 0.03 µs / 14.67 µs (474.2×) | 0.03 µs / 13.33 µs (388.6×) |
| `sig_decode` | 0.99 µs / 14.25 µs (14.4×) | 1.34 µs / 18.25 µs (13.7×) | 1.38 µs / 17.53 µs (12.7×) |

### Heap Allocations (`examples/alloc_check.rs`)

| Operation | `ml-dsa` v0.1.3 (44 / 65 / 87) | `fast-ml-dsa` (44 / 65 / 87) |
|---|---|---|
| `SigningKey::from_seed` | 12 / 16 / 20 allocs (66–179 KB) | **0 / 0 / 0 allocs** |
| `VerifyingKey::decode` | 6 / 8 / 10 allocs (25–74 KB) | **0 / 0 / 0 allocs** |
| `sign_deterministic` | ~2 allocs (5–9 KB) | **0 / 0 / 0 allocs** |
| `Signature::decode` | 2 allocs (5–9 KB) | **0 / 0 / 0 allocs** |
| `verify_with_context` / `verify_encoded` | 0 | **0 / 0 / 0 allocs** |

## Verification Scope

- **Unit & Exhaustive Tests (`src/lib.rs`)**:
  - Exhaustive `0..Q` verification of `power2round` and `decompose` (`gamma2 = (q-1)/32` and `(q-1)/88`).
  - 256-basis NTT / InvNTT identity and adversarial boundary tests.
  - Packing round-trips and Keccak-f[1600] / SHAKE128 / SHAKE256 parity against the `shake` crate.
  - Bit-for-bit differential parity: `avx512 == scalar` and `avx2 == scalar`.
- **Integration Tests (`tests/`)**:
  - `parity.rs`: 64 vectors × 3 parameter sets matching `ml-dsa 0.1.3` and `libcrux-ml-dsa 0.0.13` byte-for-byte.
  - `kat.rs`, `key_cache.rs`, `pkcs8.rs`, `proptests.rs`.
  - `stack.rs`: passes inside a 512 KB thread stack at both `opt-level = 0` and `--release`.
- **Assembly Audit**: Release `fast_ml_dsa` assembly (`435,109` bytes) verified to contain **0 `div`/`idiv` instructions**, `3,706` `zmm`, `1,972` `ymm`, `70` `vpternlogq`, and `3` `vpcompressd`.
- **Zero-Allocation Audit**: `cargo run --release --example alloc_check` verified `allocs=0 reallocs=0` on all 11 operations across ML-DSA-44, 65, and 87.
- **Not Executed on This Host**: The `aarch64` NEON backend (`src/keccak/neon.rs` and partial polynomial kernels in `src/simd/neon.rs`) was authored but **not compiled or executed** on the `x86_64` verification machine.

## Commands

```powershell
cargo test --release --all-features
cargo test --no-default-features
cargo run --release --example alloc_check
cargo bench --bench compare
```

For full baseline profiling methodology and bottleneck attribution, see [`baseline-prof/BASELINE_PROFILE.md`](baseline-prof/BASELINE_PROFILE.md).
