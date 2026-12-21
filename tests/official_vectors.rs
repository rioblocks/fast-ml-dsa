//! Official NIST ACVP and C2SP Wycheproof ML-DSA vectors (see `tests/vectors/README.md`).
//!
//! Every vector in every file must be handled: an unknown group type, interface, hash or
//! invalid-key reason panics instead of being skipped, and each test asserts the exact number
//! of vectors and checks it ran. A check is one comparison of a library result against the
//! official expectation; most vectors are checked through several API paths.

use fast_ml_dsa::{
    B32, EncodedSignature, EncodedVerifyingKey, ExpandedSigningKey, ExpandedSigningKeyBytes,
    MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, Signature, SigningKey, VerifyingKey,
};
use hybrid_array::{Array, typenum::U64};
use serde_json::Value;
use sha2::Digest;
use shake::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};
use std::{collections::BTreeSet, fs, path::PathBuf};

type Mu = Array<u8, U64>;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq, Eq)]
struct Tally {
    vectors: usize,
    checks: usize,
}

impl Tally {
    fn check(&mut self, ok: bool, id: &str, what: &str) {
        assert!(ok, "{id}: {what}");
        self.checks += 1;
    }
}

fn vectors_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/vectors")
}

fn load(rel: &str) -> Value {
    let path = vectors_dir().join(rel);
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().unwrap_or_else(|| panic!("missing array `{key}`"))
}

fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or_else(|| panic!("missing string `{key}`"))
}

/// Decode a hex field, or `None` if the field is absent or null.
fn opt_bytes(v: &Value, key: &str) -> Option<Vec<u8>> {
    match &v[key] {
        Value::Null => None,
        Value::String(s) => Some(hex::decode(s).unwrap_or_else(|e| panic!("`{key}`: {e}"))),
        other => panic!("`{key}` is not a string: {other}"),
    }
}

fn bytes(v: &Value, key: &str) -> Vec<u8> {
    opt_bytes(v, key).unwrap_or_else(|| panic!("missing hex field `{key}`"))
}

fn b32(v: &Value, key: &str) -> B32 {
    B32::try_from(bytes(v, key).as_slice()).expect("32-byte field")
}

fn mu64(b: &[u8]) -> Mu {
    Mu::try_from(b).expect("64-byte mu")
}

fn shake256(parts: &[&[u8]]) -> Mu {
    let mut h = Shake256::default();
    for p in parts {
        h.update(p);
    }
    let mut out = Mu::default();
    h.finalize_xof().read(&mut out);
    out
}

/// `mu = SHAKE256(SHAKE256(pk, 64) || M', 64)`, computed without the library under test.
fn reference_mu(pk: &[u8], m_prime: &[u8]) -> Mu {
    shake256(&[&shake256(&[pk]), m_prime])
}

/// `M' = 0 || len(ctx) || ctx || M` (FIPS 204 Algorithm 2).
fn pure_m_prime(ctx: &[u8], msg: &[u8]) -> Vec<u8> {
    let len = u8::try_from(ctx.len()).expect("context fits in 255 bytes");
    [&[0, len], ctx, msg].concat()
}

/// `M' = 1 || len(ctx) || ctx || OID || PH(M)` (FIPS 204 Algorithm 4).
fn prehash_m_prime(ctx: &[u8], msg: &[u8], alg: &str) -> Vec<u8> {
    // Last arc of 2.16.840.1.101.3.4.2.x, and the digest.
    let (arc, digest) = match alg {
        "SHA2-256" => (1, sha2::Sha256::digest(msg).to_vec()),
        "SHA2-384" => (2, sha2::Sha384::digest(msg).to_vec()),
        "SHA2-512" => (3, sha2::Sha512::digest(msg).to_vec()),
        "SHA2-224" => (4, sha2::Sha224::digest(msg).to_vec()),
        "SHA2-512/224" => (5, sha2::Sha512_224::digest(msg).to_vec()),
        "SHA2-512/256" => (6, sha2::Sha512_256::digest(msg).to_vec()),
        "SHA3-224" => (7, sha3::Sha3_224::digest(msg).to_vec()),
        "SHA3-256" => (8, sha3::Sha3_256::digest(msg).to_vec()),
        "SHA3-384" => (9, sha3::Sha3_384::digest(msg).to_vec()),
        "SHA3-512" => (10, sha3::Sha3_512::digest(msg).to_vec()),
        "SHAKE-128" => {
            let mut h = shake::Shake128::default();
            h.update(msg);
            let mut out = vec![0; 32];
            h.finalize_xof().read(&mut out);
            (11, out)
        }
        "SHAKE-256" => (12, shake256(&[msg]).to_vec()),
        other => panic!("unhandled pre-hash algorithm {other}"),
    };
    let oid = [0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, arc];
    let len = u8::try_from(ctx.len()).expect("context fits in 255 bytes");
    [&[1, len], ctx, &oid, &digest].concat()
}

/// RNG that returns the vector's `rnd` once and fails if asked for anything else.
#[cfg(feature = "rand_core")]
struct OneShotRng(Option<B32>);

#[cfg(feature = "rand_core")]
impl signature::rand_core::TryRng for OneShotRng {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        panic!("signing must read `rnd` with one 32-byte request")
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        panic!("signing must read `rnd` with one 32-byte request")
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        dst.copy_from_slice(&self.0.take().expect("`rnd` read twice"));
        Ok(())
    }
}

#[cfg(feature = "rand_core")]
impl signature::rand_core::TryCryptoRng for OneShotRng {}

/// Run `$f::<P>` for the parameter set named by an ACVP or Wycheproof field.
macro_rules! dispatch {
    ($name:expr, $f:ident($($arg:expr),*)) => {
        match $name {
            "ML-DSA-44" => $f::<MlDsa44>($($arg),*),
            "ML-DSA-65" => $f::<MlDsa65>($($arg),*),
            "ML-DSA-87" => $f::<MlDsa87>($($arg),*),
            other => panic!("unhandled parameter set {other}"),
        }
    };
}

/// Key sizes accepted by the typed API; other lengths cannot be passed to the library at all.
fn sized<T: for<'a> TryFrom<&'a [u8]>>(b: &[u8]) -> Option<T> {
    T::try_from(b).ok()
}

// ---------------------------------------------------------------------------
// Signing and verification through every applicable API path
// ---------------------------------------------------------------------------

enum Input<'a> {
    /// Message and context for the external interface.
    Pure { msg: &'a [u8], ctx: &'a [u8] },
    /// Already formatted `M'` for the internal interface.
    Formatted(&'a [u8]),
    /// Precomputed `mu`.
    Mu(&'a Mu),
}

/// Sign `input` and compare with the official signature, then verify the official signature.
fn check_sign<P: MlDsaParams>(
    t: &mut Tally,
    id: &str,
    esk: &ExpandedSigningKey<P>,
    input: &Input<'_>,
    rnd: Option<&B32>,
    want: &[u8],
) {
    let zero = B32::default();
    let vk = esk.verifying_key();
    let mut same = |sig: Signature<P>, what: &str| {
        t.check(sig.encode().as_slice() == want, id, what);
    };
    match input {
        Input::Pure { msg, ctx } => {
            let m_prime = pure_m_prime(ctx, msg);
            same(esk.sign_internal(&[&m_prime], rnd.unwrap_or(&zero)), "sign_internal(M')");
            match rnd {
                None => {
                    same(esk.sign_deterministic(msg, ctx).unwrap(), "sign_deterministic");
                }
                #[cfg(feature = "rand_core")]
                Some(r) => {
                    let sig = esk.sign_randomized(msg, ctx, &mut OneShotRng(Some(*r)));
                    same(sig.unwrap(), "sign_randomized");
                }
                #[cfg(not(feature = "rand_core"))]
                Some(_) => {}
            }
        }
        Input::Formatted(m_prime) => {
            same(esk.sign_internal(&[m_prime], rnd.unwrap_or(&zero)), "sign_internal");
        }
        Input::Mu(mu) => match rnd {
            None => same(esk.sign_mu_deterministic(mu), "sign_mu_deterministic"),
            #[cfg(feature = "rand_core")]
            Some(r) => {
                let sig = esk.sign_mu_randomized(mu, &mut OneShotRng(Some(*r)));
                same(sig.unwrap(), "sign_mu_randomized");
            }
            // Hedged signing of a precomputed `mu` needs an RNG; the official signature is
            // still verified below.
            #[cfg(not(feature = "rand_core"))]
            Some(_) => {}
        },
    }
    check_verify::<P>(t, id, vk.encode().as_slice(), input, want, true);
}

/// Verify through the cold (wire bytes) and warm (cached key) paths.
fn check_verify<P: MlDsaParams>(
    t: &mut Tally,
    id: &str,
    pk: &[u8],
    input: &Input<'_>,
    sig: &[u8],
    want: bool,
) {
    let (Some(pk), Some(sig)) = (
        sized::<EncodedVerifyingKey<P>>(pk),
        sized::<EncodedSignature<P>>(sig),
    ) else {
        t.check(!want, id, "a key or signature of the wrong length must be invalid");
        return;
    };
    let vk = VerifyingKey::<P>::decode(&pk);
    let decoded = Signature::<P>::decode(&sig);
    t.check(vk.encode() == pk, id, "public key round-trip");
    if let Some(s) = &decoded {
        t.check(s.encode() == sig, id, "signature round-trip");
    }
    // `Signature::decode` may reject malformed encodings, but never a valid signature.
    t.check(!want || decoded.is_some(), id, "Signature::decode rejected a valid signature");
    let warm = |f: &dyn Fn(&Signature<P>) -> bool| decoded.as_ref().is_some_and(f);

    let mu = match input {
        Input::Pure { msg, ctx } => {
            let cold = VerifyingKey::<P>::verify_encoded(&pk, msg, ctx, &sig);
            t.check(cold == want, id, "verify_encoded");
            t.check(vk.verify_encoded_sig(msg, ctx, &sig) == want, id, "verify_encoded_sig");
            let ok = warm(&|s| vk.verify_with_context(msg, ctx, s));
            t.check(ok == want, id, "verify_with_context");
            let computed = vk.compute_mu(
                |h| {
                    h.update(msg);
                    Ok(())
                },
                ctx,
            );
            if ctx.len() > 255 {
                t.check(!want && computed.is_err(), id, "a context over 255 bytes must fail");
                return;
            }
            let mu = reference_mu(&pk, &pure_m_prime(ctx, msg));
            t.check(computed.is_ok_and(|m| m == mu), id, "compute_mu");
            mu
        }
        Input::Formatted(m_prime) => {
            let ok = warm(&|s| vk.verify_internal(m_prime, s));
            t.check(ok == want, id, "verify_internal");
            reference_mu(&pk, m_prime)
        }
        Input::Mu(mu) => **mu,
    };
    let cold = VerifyingKey::<P>::verify_encoded_mu(&pk, &mu, &sig);
    t.check(cold == want, id, "verify_encoded_mu");
    t.check(warm(&|s| vk.verify_mu(&mu, s)) == want, id, "verify_mu");
}

// ---------------------------------------------------------------------------
// NIST ACVP
// ---------------------------------------------------------------------------

/// Pair each ACVP prompt with its expected result by group and test id.
fn acvp(mode: &str, mut f: impl FnMut(&mut Tally, &str, &Value, &Value, &Value)) -> Tally {
    let prompt = load(&format!("acvp/ML-DSA-{mode}-FIPS204/prompt.json"));
    let expected = load(&format!("acvp/ML-DSA-{mode}-FIPS204/expectedResults.json"));
    assert_eq!(text(&prompt, "algorithm"), "ML-DSA");
    assert_eq!(text(&prompt, "mode"), mode);
    assert_eq!(prompt["vsId"], expected["vsId"]);
    let (groups, results) = (list(&prompt, "testGroups"), list(&expected, "testGroups"));
    assert_eq!(groups.len(), results.len());

    let mut t = Tally::default();
    for (g, r) in groups.iter().zip(results) {
        assert_eq!(g["tgId"], r["tgId"]);
        let (tests, wants) = (list(g, "tests"), list(r, "tests"));
        assert_eq!(tests.len(), wants.len());
        for (case, want) in tests.iter().zip(wants) {
            assert_eq!(case["tcId"], want["tcId"]);
            let id = format!("ACVP {mode} tgId {} tcId {}", g["tgId"], case["tcId"]);
            f(&mut t, &id, g, case, want);
            t.vectors += 1;
        }
    }
    t
}

/// Build the ACVP input for a group and pass it to `f`.
fn with_acvp_input<R>(g: &Value, case: &Value, f: impl FnOnce(&Input<'_>) -> R) -> R {
    match (text(g, "signatureInterface"), g["preHash"].as_str(), g["externalMu"].as_bool()) {
        ("external", Some("pure"), _) => f(&Input::Pure {
            msg: &bytes(case, "message"),
            ctx: &bytes(case, "context"),
        }),
        ("external", Some("preHash"), _) => f(&Input::Formatted(&prehash_m_prime(
            &bytes(case, "context"),
            &bytes(case, "message"),
            text(case, "hashAlg"),
        ))),
        ("internal", _, Some(false)) => f(&Input::Formatted(&bytes(case, "message"))),
        ("internal", _, Some(true)) => f(&Input::Mu(&mu64(&bytes(case, "mu")))),
        other => panic!("unhandled ACVP interface {other:?}"),
    }
}

fn acvp_keygen_case<P: MlDsaParams>(t: &mut Tally, id: &str, case: &Value, want: &Value) {
    let seed: Seed = b32(case, "seed");
    let (pk, sk) = (bytes(want, "pk"), bytes(want, "sk"));

    let key = SigningKey::<P>::from_seed(&seed);
    t.check(key.verifying_key_encoded().as_slice() == pk, id, "from_seed public key");
    #[allow(deprecated)]
    let expanded = key.expanded_key().to_expanded();
    t.check(expanded.as_slice() == sk, id, "from_seed private key");

    let (pk2, sk2) = SigningKey::<P>::generate_keypair_encoded(&seed);
    t.check(pk2.as_slice() == pk, id, "generate_keypair_encoded public key");
    t.check(sk2.as_slice() == sk, id, "generate_keypair_encoded private key");

    let imported = ExpandedSigningKey::<P>::try_from_expanded(&sized(&sk).unwrap()).unwrap();
    t.check(imported.verifying_key().encode().as_slice() == pk, id, "public key from sk");
    #[allow(deprecated)]
    let round_trip = imported.to_expanded();
    t.check(round_trip.as_slice() == sk, id, "private key round-trip");
}

fn acvp_siggen_case<P: MlDsaParams>(
    t: &mut Tally,
    id: &str,
    g: &Value,
    case: &Value,
    want: &Value,
) {
    let sk = sized::<ExpandedSigningKeyBytes<P>>(&bytes(case, "sk")).expect("sk length");
    let esk = ExpandedSigningKey::<P>::try_from_expanded(&sk).unwrap();
    let rnd = opt_bytes(case, "rnd").map(|r| B32::try_from(r.as_slice()).unwrap());
    assert_eq!(rnd.is_none(), g["deterministic"].as_bool().unwrap(), "{id}: rnd");
    with_acvp_input(g, case, |input| {
        check_sign(t, id, &esk, input, rnd.as_ref(), &bytes(want, "signature"));
    });
}

fn acvp_sigver_case<P: MlDsaParams>(
    t: &mut Tally,
    id: &str,
    g: &Value,
    case: &Value,
    want: &Value,
) {
    let passed = want["testPassed"].as_bool().expect("testPassed");
    with_acvp_input(g, case, |input| {
        let (pk, sig) = (bytes(case, "pk"), bytes(case, "signature"));
        check_verify::<P>(t, id, &pk, input, &sig, passed);
    });
}

#[test]
fn acvp_keygen() {
    let t = acvp("keyGen", |t, id, g, case, want| {
        dispatch!(text(g, "parameterSet"), acvp_keygen_case(t, id, case, want));
    });
    assert_eq!(t, Tally { vectors: 75, checks: 450 });
}

#[test]
fn acvp_siggen() {
    let t = acvp("sigGen", |t, id, g, case, want| {
        dispatch!(text(g, "parameterSet"), acvp_siggen_case(t, id, g, case, want));
    });
    // 45 hedged external and 45 hedged `mu` vectors are also signed through the RNG interfaces.
    let rng = if cfg!(feature = "rand_core") { 90 } else { 0 };
    assert_eq!(t, Tally { vectors: 360, checks: 2700 + rng });
}

#[test]
fn acvp_sigver() {
    let t = acvp("sigVer", |t, id, g, case, want| {
        dispatch!(text(g, "parameterSet"), acvp_sigver_case(t, id, g, case, want));
    });
    assert_eq!(t, Tally { vectors: 180, checks: 1134 });
}

// ---------------------------------------------------------------------------
// C2SP Wycheproof
// ---------------------------------------------------------------------------

fn wycheproof(kind: &str, f: fn(&mut Tally, &str, &str, &Value, &Value)) -> Tally {
    let mut total = Tally::default();
    for level in [44, 65, 87] {
        let file = load(&format!("wycheproof/mldsa_{level}_{kind}_test.json"));
        let name = text(&file, "algorithm");
        assert_eq!(name, format!("ML-DSA-{level}"));
        let mut t = Tally::default();
        for g in list(&file, "testGroups") {
            for case in list(g, "tests") {
                let id = format!(
                    "Wycheproof {name} {kind} tcId {} ({})",
                    case["tcId"],
                    text(case, "comment")
                );
                f(&mut t, name, &id, g, case);
                t.vectors += 1;
            }
        }
        assert_eq!(Some(t.vectors as u64), file["numberOfTests"].as_u64());
        total.vectors += t.vectors;
        total.checks += t.checks;
    }
    total
}

fn is_valid(case: &Value) -> bool {
    match text(case, "result") {
        "valid" => true,
        "invalid" => false,
        other => panic!("unhandled Wycheproof result {other}"),
    }
}

fn has_flag(case: &Value, flag: &str) -> bool {
    list(case, "flags").iter().any(|f| f == flag)
}

fn wycheproof_sign_case<P: MlDsaParams>(
    t: &mut Tally,
    id: &str,
    esk: &ExpandedSigningKey<P>,
    g: &Value,
    case: &Value,
) {
    let vk = esk.verifying_key();
    t.check(vk.encode().as_slice() == bytes(g, "publicKey"), id, "public key");

    let msg = opt_bytes(case, "msg");
    let ctx = opt_bytes(case, "ctx").unwrap_or_default();
    let rnd = opt_bytes(case, "rnd").map(|r| B32::try_from(r.as_slice()).unwrap());
    if !is_valid(case) {
        assert!(has_flag(case, "InvalidContext"), "{id}: unhandled invalid case");
        let msg = msg.expect("msg");
        t.check(esk.sign_deterministic(&msg, &ctx).is_err(), id, "oversized context");
        return;
    }
    let sig = bytes(case, "sig");
    let mu = mu64(&bytes(case, "mu"));
    if let Some(msg) = &msg {
        let want_mu = reference_mu(&vk.encode(), &pure_m_prime(&ctx, msg));
        t.check(want_mu == mu, id, "official mu");
        check_sign(t, id, esk, &Input::Pure { msg, ctx: &ctx }, rnd.as_ref(), &sig);
    } else {
        assert!(has_flag(case, "Internal"), "{id}: no msg");
    }
    check_sign(t, id, esk, &Input::Mu(&mu), rnd.as_ref(), &sig);
}

fn wycheproof_seed_case<P: PkParams>(t: &mut Tally, id: &str, g: &Value, case: &Value) {
    let Some(seed) = sized::<Seed>(&bytes(g, "privateSeed")) else {
        assert!(has_flag(case, "IncorrectPrivateKeyLength"), "{id}: seed length");
        t.check(!is_valid(case), id, "a seed of the wrong length must be invalid");
        return;
    };
    let key = SigningKey::<P>::from_seed(&seed);
    #[cfg(feature = "pkcs8")]
    if let Some(der) = opt_bytes(g, "privateKeyPkcs8") {
        use pkcs8::DecodePrivateKey;
        let imported = SigningKey::<P>::from_pkcs8_der(&der).expect("PKCS#8 private key");
        t.check(imported.to_seed() == seed, id, "PKCS#8 seed");
    }
    wycheproof_sign_case(t, id, key.expanded_key(), g, case);
}

fn wycheproof_noseed_case<P: MlDsaParams>(t: &mut Tally, id: &str, g: &Value, case: &Value) {
    let Some(sk) = sized::<ExpandedSigningKeyBytes<P>>(&bytes(g, "privateKey")) else {
        assert!(has_flag(case, "IncorrectPrivateKeyLength"), "{id}: key length");
        t.check(!is_valid(case), id, "a private key of the wrong length must be invalid");
        return;
    };
    match ExpandedSigningKey::<P>::try_from_expanded(&sk) {
        Ok(esk) => {
            assert!(!has_flag(case, "InvalidPrivateKey"), "{id}: malformed key accepted");
            wycheproof_sign_case(t, id, &esk, g, case);
        }
        Err(_) => {
            let expected = !is_valid(case) && has_flag(case, "InvalidPrivateKey");
            t.check(expected, id, "try_from_expanded rejected a valid key");
        }
    }
}

fn wycheproof_verify_case<P: PkParams>(t: &mut Tally, id: &str, g: &Value, case: &Value) {
    let pk = bytes(g, "publicKey");
    #[cfg(feature = "pkcs8")]
    {
        use pkcs8::DecodePublicKey;
        let imported = VerifyingKey::<P>::from_public_key_der(&bytes(g, "publicKeyDer"));
        let want = sized::<EncodedVerifyingKey<P>>(&pk);
        t.check(imported.ok().map(|k| k.encode()) == want, id, "SPKI public key");
    }
    let ctx = opt_bytes(case, "ctx").unwrap_or_default();
    let input = Input::Pure { msg: &bytes(case, "msg"), ctx: &ctx };
    check_verify::<P>(t, id, &pk, &input, &bytes(case, "sig"), is_valid(case));
}

/// `MlDsaParams`, plus the algorithm identifier needed for DER keys when `pkcs8` is enabled.
#[cfg(feature = "pkcs8")]
trait PkParams:
    MlDsaParams
    + pkcs8::spki::AssociatedAlgorithmIdentifier<Params = pkcs8::der::AnyRef<'static>>
{
}
#[cfg(not(feature = "pkcs8"))]
trait PkParams: MlDsaParams {}
impl PkParams for MlDsa44 {}
impl PkParams for MlDsa65 {}
impl PkParams for MlDsa87 {}

#[test]
fn wycheproof_sign_seed() {
    let t = wycheproof("sign_seed", |t, name, id, g, case| {
        dispatch!(name, wycheproof_seed_case(t, id, g, case));
    });
    // 245 vectors also carry a PKCS#8 key; 3 hedged vectors are signed through 2 RNG interfaces.
    let der = if cfg!(feature = "pkcs8") { 245 } else { 0 };
    let rng = if cfg!(feature = "rand_core") { 6 } else { 0 };
    assert_eq!(t, Tally { vectors: 287, checks: 4730 + der + rng });
}

#[test]
fn wycheproof_sign_noseed() {
    let t = wycheproof("sign_noseed", |t, name, id, g, case| {
        dispatch!(name, wycheproof_noseed_case(t, id, g, case));
    });
    let rng = if cfg!(feature = "rand_core") { 6 } else { 0 };
    assert_eq!(t, Tally { vectors: 220, checks: 3583 + rng });
}

#[test]
fn wycheproof_verify() {
    let t = wycheproof("verify", |t, name, id, g, case| {
        dispatch!(name, wycheproof_verify_case(t, id, g, case));
    });
    // Every vector also carries an SPKI public key.
    let der = if cfg!(feature = "pkcs8") { 631 } else { 0 };
    assert_eq!(t, Tally { vectors: 631, checks: 5286 + der });
}

// ---------------------------------------------------------------------------
// File integrity
// ---------------------------------------------------------------------------

/// The JSON files are exactly the upstream files listed in `SHA256SUMS`.
#[test]
fn vector_files_match_checksums() {
    let dir = vectors_dir();
    let sums = fs::read_to_string(dir.join("SHA256SUMS")).unwrap();
    let mut listed = BTreeSet::new();
    for line in sums.lines() {
        let (want, name) = line.split_once("  ").expect("`<sha256>  <path>` line");
        let got = hex::encode(sha2::Sha256::digest(fs::read(dir.join(name)).unwrap()));
        assert_eq!(got, want, "{name} differs from the upstream file");
        listed.insert(name.to_owned());
    }

    let mut found = BTreeSet::new();
    let mut pending = vec![dir.clone()];
    while let Some(d) = pending.pop() {
        for entry in fs::read_dir(d).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "json") {
                let rel = path.strip_prefix(&dir).unwrap();
                found.insert(rel.to_str().unwrap().replace('\\', "/"));
            }
        }
    }
    assert_eq!(found, listed, "files on disk and in SHA256SUMS differ");
    assert_eq!(found.len(), 15);
}
