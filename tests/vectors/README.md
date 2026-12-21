# Official ML-DSA test vectors

Unmodified copies of the public ML-DSA (FIPS 204) test vectors, run by
[`tests/official_vectors.rs`](../official_vectors.rs). They are in the Git
repository only and are not part of the crates.io package.

| Folder | Upstream | Commit | Vectors | Licence |
|---|---|---|---|---|
| `acvp/` | [usnistgov/ACVP-Server](https://github.com/usnistgov/ACVP-Server), `gen-val/json-files/ML-DSA-{keyGen,sigGen,sigVer}-FIPS204` (`prompt.json` and `expectedResults.json`) | `3adf0837732eab0f801b387692b2db2166687208` | 615 | NIST notice, [`acvp/LICENSE`](acvp/LICENSE) |
| `wycheproof/` | [C2SP/wycheproof](https://github.com/C2SP/wycheproof), `testvectors_v1/mldsa_*_test.json` | `cb2308fa39a7451e03405ef4796d62dc9924d82d` | 1,138 | Apache-2.0, [`wycheproof/LICENSE`](wycheproof/LICENSE) |

`ML-DSA-sigGen-FIPS204-tr1` in ACVP-Server is not included. It repeats the
signature generation tests and adds seed-format private keys, which the
Wycheproof `sign_seed` files cover.

`SHA256SUMS` lists every JSON file. The test checks it, so an edited, missing or
unlisted file fails.

The private keys here are published test data. Never use them for anything else.

## Updating

1. Copy the files from a newer upstream commit without editing them.
2. Update the commits and vector counts above.
3. From this folder, regenerate the checksums:
   `find . -name '*.json' | sed 's|^\./||' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS`
4. Run `cargo test --test official_vectors` and update the expected counts in
   the test after checking why they changed.
