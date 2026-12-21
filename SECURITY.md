# Security Policy

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

To report a suspected vulnerability in `fast-ml-dsa`, use one of the following private channels:

1. **GitHub Security Advisories (preferred):**
   Open a private advisory via the repository's **Security -> Advisories -> Report a vulnerability** page:
   `https://github.com/igorls/fast-ml-dsa/security/advisories/new`

2. **Email (placeholder — replace before publication):**
   `security@example.com` *(TODO: replace with maintainer's private disclosure address before publishing to crates.io)*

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

`fast-ml-dsa` has undergone an internal source review and dynamic testing pass (`Claude Mythos 5.2`, documented in `SECURITY_AUDIT.md`), including cross-engine vector testing, mutation testing, guard-page bounds testing on AVX2/AVX-512, and `qemu-aarch64` NEON verification. **This review is not a formal proof and is not a substitute for an independent external human cryptographic audit.** Evaluate risk accordingly before using this crate in high-assurance production systems.

See the [Security](README.md#security) section of `README.md` for documented timing behavior, secret wiping, stack usage, deterministic vs. hedged signing, and known limitations.
