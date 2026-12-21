# Baseline Performance Profile: `ml-dsa` v0.1.3 (FIPS 204)

## 1. Environment & Methodology

- **CPU:** AMD Ryzen 9 9950X3D (16C/32T, Zen 5, AVX2 + AVX-512F/VL/BW/DQ/VBMI/VNNI + BMI1/BMI2)
- **Calibrated TSC:** 4291.92–4291.93 cycles/µs (~4.29 GHz base clock)
- **Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`
- **Target baseline crate:** `ml-dsa = "0.1.3"` (with `module-lattice = "0.2.7"`, `shake = "0.1.0"`, `keccak = "0.2.4"`, `ctutils = "0.4.9"`, `cmov = "0.5.4"`)
- **SIMD reference ceiling:** `libcrux-ml-dsa = "0.0.13"` (runtime AVX2 dispatch on `x86_64`)
- **Profiles run:**
  1. **Portable release** (`cargo run --release` — default x86_64 baseline, `avx2=false`, `avx512f=false`, `bmi2=false` at compile time; `keccak 0.2.4` uses runtime dispatch to AVX-512 single-lane `p1600_avx512_single`).
  2. **Native release** (`RUSTFLAGS="-C target-cpu=native"` — `avx2=true`, `avx512f=true`, `bmi2=true` at compile time). Note: an initial native run experienced transient mid-run contention and was re-run cleanly; all native numbers below are from the clean re-run.
  3. **Heap allocation profile** (`alloc-prof` binary with counting `#[global_allocator]` wrapping `std::alloc::System`, separated from timing binaries so allocator instrumentation adds zero timing bias).
- **Corpus:** 64 deterministic seeds, 64 deterministic 64-byte messages, and 64 deterministic 16-byte contexts. Signing benchmarks average across all 64 messages to smooth rejection-sampling variance.
- **Timing methodology:** `std::time::Instant` with ≥80 ms warmup and 50 timed batches (each batch ≥4 ms). Phase attribution uses RDTSC inside `instrumented-ml-dsa` (an exact copy of `ml-dsa 0.1.3` source without `pkcs8`).
- **Equivalence check:** Verified **byte-for-byte parity** for verifying keys and deterministic signatures across `ml-dsa 0.1.3`, `instrumented-ml-dsa`, and `libcrux-ml-dsa 0.0.13` on `MlDsa44`, `MlDsa65`, and `MlDsa87` (both portable and native runs passed).

---

## 2. Macro Benchmarks: Portable vs Native vs `libcrux-ml-dsa`

All latencies are **median µs** (throughput in ops/s in parentheses where helpful). Lower is better.

### ML-DSA-44 (`K=4, L=4, η=2, γ₁=2¹⁷, γ₂=(q-1)/88`)

| Operation | `ml-dsa` Portable (µs) | `ml-dsa` Native (µs) | Native Gain | `libcrux` Portable (µs) | `libcrux` Native (µs) |
|---|---:|---:|---:|---:|---:|
| `keygen_from_seed` | 70.30 | 56.31 | 1.25x | 20.58 (3.42x) | 12.30 (4.58x) |
| `keygen_full_upstream` | 77.86 | 75.23 | 1.03x | 20.58 (3.78x) | 12.30 (6.12x) |
| `sign_warm` (64-msg avg) | 362.53 | 335.54 | 1.08x | — | — |
| `sign_warm_and_encode` | 405.61 | 336.60 | 1.20x | — | — |
| `sign_cold_from_expanded` | 405.90 | 411.25 | 0.99x | 61.86 (6.56x) | 51.37 (8.01x) |
| `sign_cold_from_seed` | 418.80 | 404.98 | 1.03x | — | — |
| `verify_warm` (64-msg avg) | 28.74 | 26.07 | 1.10x | — | — |
| `verify_cold_wire` | 65.03 | 66.95 | 0.97x | 23.12 (2.81x) | 14.73 (4.55x) |
| `vk_decode` | 26.67 | 28.87 | 0.92x | — | — |
| `sig_encode` | 5.65 | 7.10 | 0.80x | — | — |
| `sig_decode` | 8.39 | 9.88 | 0.85x | — | — |
| `round_trip` (64-msg avg) | 445.71 | 427.84 | 1.04x | — | — |

### ML-DSA-65 (`K=6, L=5, η=4, γ₁=2¹⁹, γ₂=(q-1)/32`)

| Operation | `ml-dsa` Portable (µs) | `ml-dsa` Native (µs) | Native Gain | `libcrux` Portable (µs) | `libcrux` Native (µs) |
|---|---:|---:|---:|---:|---:|
| `keygen_from_seed` | 103.51 | 114.98 | 0.90x | 35.44 (2.92x) | 21.65 (5.31x) |
| `keygen_full_upstream` | 126.43 | 142.91 | 0.88x | 35.44 (3.57x) | 21.65 (6.60x) |
| `sign_warm` (64-msg avg) | 623.91 | 607.20 | 1.03x | — | — |
| `sign_warm_and_encode` | 618.98 | 635.94 | 0.97x | — | — |
| `sign_cold_from_expanded` | 734.45 | 652.11 | 1.13x | 104.07 (7.06x) | 94.90 (6.87x) |
| `sign_cold_from_seed` | 791.57 | 649.09 | 1.22x | — | — |
| `verify_warm` (64-msg avg) | 45.33 | 35.13 | 1.29x | — | — |
| `verify_cold_wire` | 100.50 | 96.11 | 1.05x | 37.93 (2.65x) | 22.75 (4.22x) |
| `vk_decode` | 47.82 | 50.46 | 0.95x | — | — |
| `sig_encode` | 7.03 | 8.04 | 0.87x | — | — |
| `sig_decode` | 10.39 | 11.77 | 0.88x | — | — |
| `round_trip` (64-msg avg) | 768.97 | 686.05 | 1.12x | — | — |

### ML-DSA-87 (`K=8, L=7, η=2, γ₁=2¹⁹, γ₂=(q-1)/32`)

| Operation | `ml-dsa` Portable (µs) | `ml-dsa` Native (µs) | Native Gain | `libcrux` Portable (µs) | `libcrux` Native (µs) |
|---|---:|---:|---:|---:|---:|
| `keygen_from_seed` | 147.19 | 138.78 | 1.06x | 56.10 (2.62x) | 30.91 (4.49x) |
| `keygen_full_upstream` | 177.68 | 175.35 | 1.01x | 56.10 (3.17x) | 30.91 (5.67x) |
| `sign_warm` (64-msg avg) | 502.62 | 456.51 | 1.10x | — | — |
| `sign_warm_and_encode` | 512.44 | 463.72 | 1.11x | — | — |
| `sign_cold_from_expanded` | 600.81 | 550.09 | 1.09x | 109.51 (5.49x) | 92.17 (5.97x) |
| `sign_cold_from_seed` | 652.93 | 589.02 | 1.11x | — | — |
| `verify_warm` (64-msg avg) | 57.90 | 46.01 | 1.26x | — | — |
| `verify_cold_wire` | 150.53 | 149.81 | 1.00x | 63.48 (2.37x) | 34.53 (4.34x) |
| `vk_decode` | 80.76 | 84.46 | 0.96x | — | — |
| `sig_encode` | 9.89 | 11.83 | 0.84x | — | — |
| `sig_decode` | 14.50 | 16.59 | 0.87x | — | — |
| `round_trip` (64-msg avg) | 716.68 | 633.96 | 1.13x | — | — |

> **Note:** `libcrux` `sign cold` and `verify cold` include unpacking the raw key bytes and expanding `A_hat` on every call — yet `libcrux` cold signing is still **4.59x–6.53x faster** than `ml-dsa`'s **warm** signing (which caches `A_hat`, `s1_hat`, `s2_hat`, `t0_hat`)! And `libcrux` cold verify is **1.33x–1.77x faster** than `ml-dsa`'s **warm** verify!

### Message Size Sensitivity (`MlDsa65` warm)

| Message Size | Portable Sign (µs) | Portable Verify (µs) | Native Sign (µs) | Native Verify (µs) |
|---|---:|---:|---:|---:|
| 64 B | 694.46 | 41.20 | 619.49 | 33.27 |
| 4 KB | 252.73 | 45.89 | 231.11 | 38.15 |
| 64 KB | 245.88 | 135.18 | 235.82 | 126.22 |

> **Caveat:** Section B used a single `(seed[0], ctx[0])` pair per message length, so signing latency reflects the random rejection-loop count for each specific message hash (the 64 B message hit many more attempts than 4 KB / 64 KB). Verify latency has no rejection loop and scales cleanly with SHAKE256 message absorption: ~94 µs for 64 KB (~695 MB/s).

---

## 3. Rejection Sampling Statistics (64-msg Deterministic Corpus)

| Parameter Set | Total Calls | Total Attempts | Avg Attempts | Min / Max | Total Rejections | Reject `z` | Reject `r0` | Reject `ct0` | Reject `hint` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MlDsa44` | 256 | 1232 | **4.81** | 1 / 16 | 976 | 59.0% | 41.0% | 0.0% | 0.0% |
| `MlDsa65` | 256 | 1600 | **6.25** | 1 / 38 | 1344 | 45.8% | 53.9% | 0.0% | 0.3% |
| `MlDsa87` | 256 | 884 | **3.45** | 1 / 16 | 628 | 48.4% | 51.6% | 0.0% | 0.0% |

> This explains why `MlDsa87` total sign time was lower than `MlDsa65` in this corpus (3.45 vs 6.25 attempts). Per-attempt cost scales monotonically:
> - Portable: **81.88 µs** (44) → **112.00 µs** (65) → **158.07 µs** (87)
> - Native: **67.46 µs** (44) → **87.99 µs** (65) → **137.03 µs** (87)

---

## 4. Phase Attribution Breakdown (`instrumented-ml-dsa`)

### Instrumentation Overhead Check (wall vs unmodified mean)
- **Portable:**
  - `MlDsa44`: KG -22.0% (baseline mean skewed by 159 µs p95 spike; med 70.30 vs 63.35 µs) | Sign +8.1% | Verify +2.9%
  - `MlDsa65`: KG +6.3% | Sign +11.0% | Verify +5.3%
  - `MlDsa87`: KG +5.1% | Sign +7.8% | Verify +23.8% (med 57.90 vs 73.54 µs)
- **Native:**
  - `MlDsa44`: KG -2.6% | Sign -4.2% | Verify -6.7%
  - `MlDsa65`: KG -16.9% | Sign -10.1% | Verify -1.0%
  - `MlDsa87`: KG -0.9% | Sign +3.9% | Verify +14.9%

### KeyGen (`SigningKey::from_seed`)

| Phase | 44 Port (µs / %) | 44 Nat (µs / %) | 65 Port (µs / %) | 65 Nat (µs / %) | 87 Port (µs / %) | 87 Nat (µs / %) |
|---|---:|---:|---:|---:|---:|---:|
| `kg_seed_hash` | 0.29 (0.46%) | 0.28 (0.52%) | 0.29 (0.26%) | 0.42 (0.40%) | 0.29 (0.19%) | 0.31 (0.22%) |
| `kg_expand_a` | **18.91 (30.00%)** | **19.52 (35.84%)** | **34.88 (31.53%)** | **38.16 (36.69%)** | **66.25 (42.48%)** | **67.62 (49.66%)** |
| `kg_expand_s` | 8.62 (13.68%) | 8.88 (16.30%) | **22.99 (20.78%)** | **26.05 (25.04%)** | 15.85 (10.16%) | 17.69 (12.99%) |
| `kg_s1_ntt` | 2.83 (4.49%) | 1.86 (3.42%) | 3.63 (3.28%) | 2.22 (2.14%) | 5.08 (3.26%) | 2.88 (2.12%) |
| `kg_mat_vec (A*s1)` | 3.21 (5.10%) | 0.65 (1.20%) | 5.86 (5.29%) | 1.22 (1.17%) | 10.11 (6.48%) | 1.90 (1.39%) |
| `kg_inv_ntt_add` | 7.13 (11.31%) | 4.69 (8.62%) | 10.62 (9.60%) | 7.79 (7.49%) | 14.32 (9.18%) | 9.55 (7.02%) |
| `kg_power2round` | 1.80 (2.86%) | 1.90 (3.49%) | 2.79 (2.52%) | 3.39 (3.26%) | 3.65 (2.34%) | 4.16 (3.06%) |
| `kg_pk_encode_tr` | 2.11 (3.34%) | 2.19 (4.02%) | 3.20 (2.89%) | 3.18 (3.05%) | 4.28 (2.74%) | 4.39 (3.22%) |
| `kg_vk_precompute*` | **9.01 (14.28%)** | **8.72 (16.01%)** | **13.33 (12.05%)** | **12.88 (12.38%)** | **18.19 (11.66%)** | **16.57 (12.17%)** |
| `kg_sk_precompute` | **9.13 (14.48%)** | 5.76 (10.58%) | **13.06 (11.80%)** | 8.70 (8.37%) | **17.91 (11.49%)** | 11.08 (8.14%) |
| **TOTAL** | **63.05** | **54.46** | **110.65** | **104.01** | **155.93** | **136.15** |

`*` `kg_vk_precompute` includes cloning `A_hat` row-by-row on the heap, computing `t1_2d_hat`, **and redundantly re-hashing `enc` with SHAKE256 to recompute `tr`** even though `tr` was just computed on the previous line in `from_seed`!

### Sign (`ExpandedSigningKey::raw_sign_deterministic` — per signature avg)

| Phase | 44 Port (µs / %) | 44 Nat (µs / %) | 65 Port (µs / %) | 65 Nat (µs / %) | 87 Port (µs / %) | 87 Nat (µs / %) |
|---|---:|---:|---:|---:|---:|---:|
| `sign_mu_and_rhopp` | 1.20 (0.30%) | 1.03 (0.32%) | 1.36 (0.19%) | 1.11 (0.20%) | 1.25 (0.23%) | 1.43 (0.30%) |
| `sign_expand_mask_xof` | 18.77 (4.76%) | 19.07 (5.87%) | 30.74 (4.39%) | 30.65 (5.57%) | 23.33 (4.27%) | 24.99 (5.28%) |
| `sign_expand_mask_unpack` | **32.40 (8.22%)** | **33.42 (10.30%)** | **51.77 (7.40%)** | **52.85 (9.61%)** | **38.26 (7.01%)** | **42.70 (9.02%)** |
| `sign_y_ntt` | 15.21 (3.86%) | 8.28 (2.55%) | 25.05 (3.58%) | 12.57 (2.29%) | 17.66 (3.24%) | 12.05 (2.55%) |
| `sign_ay_mat_vec (A*y)` | 19.88 (5.05%) | 4.94 (1.52%) | 44.57 (6.37%) | 9.85 (1.79%) | 40.65 (7.45%) | 13.21 (2.79%) |
| `sign_w_inv_ntt` | 19.27 (4.89%) | 6.18 (1.90%) | 38.52 (5.50%) | 11.54 (2.10%) | 26.20 (4.80%) | 9.13 (1.93%) |
| `sign_w_high_bits` | **56.85 (14.43%)** | **60.80 (18.73%)** | **108.31 (15.47%)** | **110.73 (20.13%)** | **77.37 (14.17%)** | **83.00 (17.54%)** |
| `sign_encode_w1_c_tilde` | 7.91 (2.01%) | 7.66 (2.36%) | 10.51 (1.50%) | 9.10 (1.66%) | 7.06 (1.29%) | 6.80 (1.44%) |
| `sign_sample_in_ball_ntt` | 6.40 (1.62%) | 4.69 (1.44%) | 9.03 (1.29%) | 6.39 (1.16%) | 5.11 (0.94%) | 4.49 (0.95%) |
| `sign_cs1_z` | **45.16 (11.46%)** | 25.73 (7.92%) | **72.33 (10.33%)** | 40.46 (7.36%) | 53.26 (9.76%) | 32.73 (6.92%) |
| `sign_cs2_r0` | **101.06 (25.65%)** | **85.14 (26.22%)** | **197.90 (28.27%)** | **158.63 (28.84%)** | **137.23 (25.14%)** | **120.64 (25.50%)** |
| `sign_norm_check_1` | 18.86 (4.79%) | 19.21 (5.92%) | 33.46 (4.78%) | 33.85 (6.15%) | 24.65 (4.52%) | 26.40 (5.58%) |
| `sign_ct0_hint` | **43.47 (11.03%)** | **40.52 (12.48%)** | **65.95 (9.42%)** | **61.16 (11.12%)** | **81.73 (14.97%)** | **81.10 (17.14%)** |
| `sign_norm_check_2` | 2.16 (0.55%) | 2.27 (0.70%) | 3.24 (0.46%) | 3.34 (0.61%) | 4.16 (0.76%) | 4.28 (0.90%) |
| `sign_final_z` | 4.14 (1.05%) | 4.47 (1.38%) | 5.28 (0.75%) | 5.62 (1.02%) | 6.98 (1.28%) | 8.48 (1.79%) |
| `sign_unaccounted` | 1.31 (0.33%) | 1.26 (0.39%) | 1.99 (0.28%) | 2.10 (0.38%) | 0.94 (0.17%) | 1.77 (0.37%) |
| **TOTAL (per sig)** | **394.04** | **324.67** | **700.03** | **549.96** | **545.83** | **473.17** |
| **TOTAL (per attempt)** | **81.88** | **67.46** | **112.00** | **87.99** | **158.07** | **137.03** |

### Verify (`VerifyingKey::raw_verify_with_context`)

| Phase | 44 Port (µs / %) | 44 Nat (µs / %) | 65 Port (µs / %) | 65 Nat (µs / %) | 87 Port (µs / %) | 87 Nat (µs / %) |
|---|---:|---:|---:|---:|---:|---:|
| `ver_mu` | 0.51 (1.71%) | 0.53 (2.20%) | 0.65 (1.32%) | 0.55 (1.58%) | 0.83 (1.14%) | 0.64 (1.21%) |
| `ver_sample_in_ball` | 0.49 (1.65%) | 0.52 (2.15%) | 0.61 (1.24%) | 0.60 (1.73%) | 0.79 (1.07%) | 0.79 (1.49%) |
| `ver_z_c_ntt` | 3.47 (11.59%) | 2.06 (8.55%) | 5.22 (10.54%) | 2.56 (7.42%) | 7.63 (10.38%) | 4.70 (8.90%) |
| `ver_az_mat_vec (A*z)` | 3.46 (11.55%) | 1.20 (4.98%) | 8.30 (16.77%) | 2.18 (6.29%) | 16.68 (22.70%) | 5.99 (11.36%) |
| `ver_ct1_sub_invntt` | **8.34 (27.86%)** | **5.13 (21.28%)** | **14.23 (28.75%)** | **7.81 (22.60%)** | **19.89 (27.08%)** | **12.07 (22.89%)** |
| `ver_use_hint` | **12.09 (40.38%)** | **13.15 (54.55%)** | **18.87 (38.13%)** | **19.31 (55.85%)** | **25.49 (34.70%)** | **26.67 (50.55%)** |
| `ver_encode_w1_hash` | 1.57 (5.26%) | 1.51 (6.27%) | 1.61 (3.25%) | 1.57 (4.53%) | 2.16 (2.94%) | 1.90 (3.59%) |
| **TOTAL** | **29.93** | **24.11** | **49.49** | **34.57** | **73.47** | **52.75** |

### Cold Decode & Encode

| Phase | 44 Port (µs) | 44 Nat (µs) | 65 Port (µs) | 65 Nat (µs) | 87 Port (µs) | 87 Nat (µs) |
|---|---:|---:|---:|---:|---:|---:|
| **VK Decode** | **28.40** | **28.80** | **49.61** | **49.90** | **83.75** | **89.03** |
| — `vk_dec_t1` | 0.37 (1.30%) | 0.29 (1.01%) | 0.51 (1.02%) | 0.45 (0.90%) | 1.47 (1.75%) | 0.89 (1.00%) |
| — `vk_dec_expand_a` | **19.35 (68.12%)** | **20.36 (70.68%)** | **36.20 (72.97%)** | **37.44 (75.04%)** | **65.46 (78.17%)** | **71.92 (80.78%)** |
| — `vk_dec_t1_2d_ntt` | 6.57 (23.12%) | 5.88 (20.40%) | 9.76 (19.66%) | 8.69 (17.41%) | 12.62 (15.07%) | 11.52 (12.94%) |
| — `vk_dec_tr` | 1.86 (6.55%) | 1.98 (6.86%) | 2.80 (5.64%) | 2.87 (5.75%) | 3.67 (4.38%) | 3.90 (4.38%) |
| **Sig Encode** | **6.29** | **6.96** | **7.36** | **8.66** | **10.60** | **12.21** |
| — `sig_enc_z` | 5.60 (88.98%) | 6.17 (88.67%) | 6.72 (91.22%) | 7.90 (91.23%) | 9.50 (89.59%) | 10.93 (89.52%) |
| — `sig_enc_hint` | 0.68 (10.74%) | 0.77 (11.09%) | 0.63 (8.53%) | 0.74 (8.58%) | 1.06 (10.03%) | 1.23 (10.10%) |
| **Sig Decode** | **8.62** | **9.54** | **11.16** | **11.28** | **15.53** | **16.04** |
| — `sig_dec_z` | 6.63 (76.89%) | 7.43 (77.85%) | 8.58 (76.95%) | 8.70 (77.16%) | 11.94 (76.91%) | 12.36 (77.02%) |
| — `sig_dec_hint` | 0.10 (1.13%) | 0.12 (1.25%) | 0.13 (1.17%) | 0.12 (1.08%) | 0.18 (1.15%) | 0.15 (0.96%) |
| — `sig_dec_norm` | 1.89 (21.89%) | 1.99 (20.81%) | 2.43 (21.81%) | 2.45 (21.69%) | 3.40 (21.89%) | 3.52 (21.97%) |

---

## 5. Primitive Microbenchmarks (`module-lattice 0.2.7` + `shake 0.1.0`)

| Primitive | Portable med (µs) | Native med (µs) | Native Speedup |
|---|---:|---:|---:|
| `ntt` (1 poly) | 0.66 | 0.42 | 1.57x |
| `ntt_inverse` (1 poly) | 0.84 | 0.32 | 2.63x |
| `pw_mul_acc` (`len=1`) | 0.30 | 0.06 | 5.00x |
| `pw_mul_acc` (`len=4`) | 0.72 | 0.13 | 5.54x |
| `pw_mul_acc` (`len=5`) | 0.88 | 0.14 | 6.29x |
| `pw_mul_acc` (`len=7`) | 1.57 | 0.19 | **8.26x** |
| `SHAKE128` 34 B → 840 B (5 blk) | 1.00 | 0.96 | 1.04x |
| `SHAKE256` 66 B → 640 B (5 blk) | 0.96 | 0.95 | 1.01x |
| `SHAKE256` 66 B → 272 B (2 blk) | 0.40 | 0.40 | 1.00x |
| `SHAKE256` 66 B → 136 B (1 blk) | 0.20 | 0.21 | 0.95x |
| `SHAKE256` 1952 B → 64 B (`H(pk)`) | 2.90 | 2.82 | 1.03x |

---

## 6. Heap Allocation Profile (`alloc-prof`)

| Operation | 44 Allocs / Bytes | 65 Allocs / Bytes | 87 Allocs / Bytes |
|---|---:|---:|---:|
| `SigningKey::from_seed` | **12** / 65,824 B | **16** / 108,864 B | **20** / 178,528 B |
| `ExpandedSigningKey::from_expanded` | 4 / 16,384 B | 6 / 30,720 B | 8 / 57,344 B |
| `ExpandedSigningKey::to_expanded` | 0 / 0 B | 0 / 0 B | 0 / 0 B |
| `sign_deterministic` (64-avg) | **2.00** / 5,120 B | **2.02** / 6,680 B | **2.03** / 9,280 B |
| `Signature::encode` | 0 / 0 B | 0 / 0 B | 0 / 0 B |
| `Signature::decode` | **2** / 5,120 B | **2** / 6,656 B | **2** / 9,216 B |
| `VerifyingKey::encode` | 0 / 0 B | 0 / 0 B | 0 / 0 B |
| `VerifyingKey::decode` | **6** / 24,672 B | **8** / 43,120 B | **10** / 73,856 B |
| `verify_with_context` | 0 / 0 B | 0 / 0 B | 0 / 0 B |

Every operation with `MaybeBox` creates heap allocations on construction/decode (1 box per row of `A_hat`, 1 per `t1`, 1 per `precomputed_values`, 1 per `expanded_key`, 1 per `seed`, 1 per `z`, 1 per `Hint`). Peak live bytes equal total allocated bytes in every single operation (no intermediate frees except rare rejected `Hint` allocations during `sign_deterministic` when `ct0` or `hint` weight check rejects).

---

## 7. Top Bottleneck Synthesis (Ranked by Impact)

1. **`decompose` / `high_bits` / `low_bits` / `use_hint` / `make_hint` (~50–65% of Sign and ~35–56% of Verify!):**
   - `ml-dsa 0.1.3` implements `Decompose` by calling `div_rem` **twice** per coefficient (once inside `mod_plus_minus` and a second time on `diff.0`), even when `high_bits` discards `r0` and `low_bits` discards `r1`.
   - It uses `ctutils` / `cmov` opaque masks for every `Elem` addition, subtraction, `div_rem`, `ct_lt`, `ct_gt`, `ct_eq`, `ct_select`, and `infinity_norm` — **even in `VerifyingKey::use_hint` on public values**!
   - Result: even with `-C target-cpu=native` (Zen 5 AVX-512), `sign_w_high_bits` (110.7 µs, **20.1%** of Sign-65), `sign_cs2_r0` (158.6 µs, **28.8%** of Sign-65), `sign_ct0_hint` (61.2 µs, **11.1%** of Sign-65 — calling `high_bits` **twice** per coeff in `make_hint`!), and `ver_use_hint` (19.3 µs, **55.9%** of Verify-65!) get **0% speedup** from AVX-512 because `cmov`/opaque barriers block auto-vectorization.
   - By contrast, the standard FIPS 204 / Dilithium branchless `decompose` uses a single multiply-shift (magic constant `11275 >> 24` for `γ₂=(q-1)/88`, `1025 >> 22` for `γ₂=(q-1)/32`), no `div_rem`, no second pass, and vectorizes trivially to AVX2/AVX-512.

2. **Scalar single-lane SHAKE / Keccak (~30–50% of KeyGen, ~68–81% of VK Decode, ~10–15% of Sign):**
   - `keccak 0.2.4` already dispatches single-lane `p1600_avx512_single` on Zen 5, so `-C target-cpu=native` gives ~0% speedup on raw SHAKE.
   - **No multi-way Keccak-f1600x4 (AVX2) or x8 (AVX-512)** is used by `shake 0.1.0` / `ml-dsa 0.1.3`. Every `RejNTTPoly` (16/30/56 calls), `RejBoundedPoly` (8/11/15 calls), and `ExpandMask` (4/5/7 calls per attempt) runs serially through a single Keccak sponge.
   - Additionally, `rej_bounded_poly` always squeezes 272 bytes (2 SHAKE256 blocks) even for `Eta=2` (`MlDsa44` and `MlDsa87`), which only needs 136 bytes (1 block) — literally 2x wasted Keccak permutations.

3. **Slow generic `BitPack` / `Encode` & `infinity_norm` (~9–10% of Sign, ~100% of `sig_encode` / `sig_decode`):**
   - `sign_expand_mask_unpack` takes **52.85 µs (9.6% of Sign-65)** — **1.7x slower than the SHAKE256 XOF that produced those bytes (30.65 µs)!**
   - Root cause: `module-lattice::encoding` loops byte-by-byte through `u128::to_le_bytes()` / `u128::from_le_bytes()` + `Elem` subtraction (`b - z`) with `assert!` per coefficient and `ctutils` barriers, preventing SIMD and unrolled bit-shifting.
   - Same root cause makes `sig_encode` (~7–12 µs) and `sig_decode` (~9–17 µs) dramatically slower than specialized fixed-width packers (`z` 18/20-bit, `t1` 10-bit, `t0` 13-bit, `w1` 4/6-bit, `s` 3/4-bit).

4. **Redundant work & algebraic representation overhead:**
   - **Redundant `tr` hash & `A_hat.clone()` in KeyGen:** `kg_vk_precompute*` costs **12–16% of KeyGen** (`8.7–16.6 µs`), duplicating `tr = H(pk)` and cloning every boxed row of `A_hat`.
   - **Canonical `[0, q)` round-tripping in NTT / `pointwise_multiply_accumulate`:** `module-lattice::montgomery` canonicalizes to `[0, q)` with a `core::hint::black_box(&mut masks)` barrier after **every** `ntt`, `ntt_inverse`, `add`, `sub`, and `pointwise_multiply_accumulate`! Staying in lazy signed/Montgomery representation inside the signing loop and `A*z - c*t1*2^d` eliminates dozens of conversions and barriers.
   - **Matrix-vector NTT:** On `MlDsa65` portable, `pw_mul_acc` is 5–8x slower without AVX2/AVX-512; even on native, explicit SIMD NTT + lazy `A_hat` multiplication keeps everything in registers and avoids intermediate `Elem` canonicalization.

5. **Heap allocation churn (`MaybeBox`):**
   - `SigningKey::from_seed` performs **12–20 heap allocations** (66–179 KB).
   - `VerifyingKey::decode` performs **6–10 heap allocations** (25–74 KB).
   - `sign_deterministic` and `Signature::decode` perform **2 heap allocations** (5–9 KB) per signature, with `Hint` stored as `Box<[[bool; 256]; K]>` (2 KB) instead of compact packed indices or bitsets!
   - Replacing per-row boxes with flat aligned storage / stack or caller-provided buffers eliminates allocator overhead and dramatically improves cache locality.
