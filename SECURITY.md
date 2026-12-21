# Security Policy

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

To report a suspected vulnerability in `fast-ml-dsa`, use one of the following private channels:

1. **GitHub Security Advisories (preferred):**
   Open a private advisory via the repository's **Security -> Advisories -> Report a vulnerability** page:
   `https://github.com/rioblocks/fast-ml-dsa/security/advisories/new`

2. **Email (fallback if you cannot use GitHub Security Advisories):**
   `security@rioblocks.io`

Please include as much of the following as practical:

- Affected version or commit hash
- Target architecture, Rust version, enabled Cargo features, and backend (`avx512`, `avx2`, `neon`, or `scalar`)
- Minimal proof of concept or reproduction steps
- Impact assessment (e.g. forgery, key recovery, panic/DoS, memory safety, timing leak)

## Disclosure Process

- We aim to acknowledge receipt within **3 business days**.
- We will coordinate a fix, regression test, and advisory timeline privately before public disclosure.
- Once a patch is released, we will publish a GitHub Security Advisory crediting the reporter (unless anonymity is requested).

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Security fixes during pre-release / initial series |

## Audit Status

`fast-ml-dsa` has undergone three internal source review and dynamic testing rounds (`Claude Mythos 5.2`) at commits `1d5e2b4` (Round 1), `aca8b7e` (Round 2), and `a8c5cb6` (Round 3), followed by remediation of Round 3 findings (`R3-1`–`R3-7`) and a pre-publication check at `8c4f1b6` with fixes at `f1d73de` (`SigningKey::clone` on Rust 1.89–1.91, README doctests, and Rust 1.89 CI dead-stack residue testing): 5,012 NIST ACVP and Wycheproof checks across 7 configurations, mutation testing, 2,403 RNG keygen parity checks, guard-page bounds testing on AVX2/AVX-512, `qemu-aarch64` NEON verification, hardened full-density dead-stack zeroization regression testing (`tests/zeroize_stack.rs`, 66/66 clean + 3 positive controls on Windows with Rust 1.92 and 1.100 at `opt-level = 1`, `2`, `3`, and `"s"`; prior 63/63 pre-publication check on x86-64 Linux with Rust 1.89 and 1.100), expanded stack tests (`tests/stack.rs`), and 9/9 Kani harnesses verified under Kani 0.68.0 (CBMC 6.11.0). **These reviews are not a formal proof and are not a substitute for an independent external human cryptographic audit.** Evaluate risk accordingly before using this crate in high-assurance production systems.

See the [Security](README.md#security) section of `README.md` for documented timing behavior, secret wiping, stack usage, deterministic vs. hedged signing, and known limitations.
