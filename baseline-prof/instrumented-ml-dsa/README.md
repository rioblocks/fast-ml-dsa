# `instrumented-ml-dsa`

This directory contains a **modified copy** of the RustCrypto [`ml-dsa`](https://github.com/RustCrypto/signatures/tree/master/ml-dsa) crate v0.1.3, dual-licensed under:

- Apache License, Version 2.0 ([`../../LICENSE-APACHE`](../../LICENSE-APACHE))
- MIT License ([`../../LICENSE-MIT`](../../LICENSE-MIT))

Copyright 2024 Trail of Bits; Copyright 2024–2026 RustCrypto Developers.

## Modifications

Modified solely to insert RDTSC cycle-counting instrumentation used to produce the baseline profile in [`../BASELINE_PROFILE.md`](../BASELINE_PROFILE.md).

This crate is excluded from the main Cargo workspace and from the published `fast-ml-dsa` crate tarball via `Cargo.toml` (`[workspace] exclude` and `package.include`).
