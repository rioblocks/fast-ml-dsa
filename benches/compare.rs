//! Head-to-head benchmark comparing `fast-ml-dsa`, `ml-dsa` v0.1.3, and `libcrux-ml-dsa` v0.0.13
//! across the exact same 64-message deterministic corpus used in `baseline-prof`.

use std::hint::black_box;
use std::time::{Duration, Instant};

const CORPUS_LEN: usize = 64;

#[derive(Clone, Copy)]
struct Stats {
    median_us: f64,
    p95_us: f64,
    ops_per_sec: f64,
}

fn bench_op(mut f: impl FnMut(usize), items_per_pass: usize) -> Stats {
    let warm_start = Instant::now();
    let mut wi = 0usize;
    while warm_start.elapsed() < Duration::from_millis(80) {
        f(wi);
        wi += 1;
    }

    let cal_start = Instant::now();
    let mut cal_iters = 0usize;
    while cal_start.elapsed() < Duration::from_millis(4) {
        f(cal_iters);
        cal_iters += 1;
    }
    let batch = cal_iters.max(1);

    let mut samples = Vec::with_capacity(50);
    let mut idx = 0usize;
    for _ in 0..50 {
        let t0 = Instant::now();
        for _ in 0..batch {
            f(idx);
            idx = idx.wrapping_add(1);
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        samples.push(elapsed_us / (batch * items_per_pass) as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median_us = samples[samples.len() / 2];
    let p95_idx = ((samples.len() as f64) * 0.95).ceil() as usize - 1;
    let p95_us = samples[p95_idx.min(samples.len() - 1)];
    Stats {
        median_us,
        p95_us,
        ops_per_sec: 1e6 / median_us,
    }
}

fn make_bytes<const N: usize>(tag: u64, i: usize) -> [u8; N] {
    let mut out = [0u8; N];
    let mut x = tag ^ (i as u64).wrapping_mul(0x517cc1b727220a95);
    for chunk in out.chunks_mut(8) {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let b = z.to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&b[..n]);
    }
    out
}

fn print_row(label: &str, fast: Stats, base: Stats, lc: Option<Stats>) {
    if let Some(l) = lc {
        println!(
            "  {:<26} fast {:>7.2} us (p95 {:>6.2}) | ml-dsa {:>7.2} us ({:>5.2}x) | libcrux {:>7.2} us ({:>4.2}x)",
            label,
            fast.median_us,
            fast.p95_us,
            base.median_us,
            base.median_us / fast.median_us,
            l.median_us,
            l.median_us / fast.median_us,
        );
    } else {
        println!(
            "  {:<26} fast {:>7.2} us (p95 {:>6.2}) | ml-dsa {:>7.2} us ({:>5.2}x) | {:>9.0} op/s",
            label,
            fast.median_us,
            fast.p95_us,
            base.median_us,
            base.median_us / fast.median_us,
            fast.ops_per_sec,
        );
    }
}

macro_rules! bench_param {
    ($name:expr, $fp:ident, $mp:ident, $lc:ident, $seeds:expr, $msgs:expr, $ctxs:expr) => {{
        println!("\n=== {} (64-message deterministic corpus) ===", $name);

        // Prepare fast-ml-dsa fixtures
        let f_seeds: Vec<fast_ml_dsa::Seed> =
            $seeds.iter().map(|s| fast_ml_dsa::Seed::from(*s)).collect();
        let f_sks: Vec<fast_ml_dsa::SigningKey<fast_ml_dsa::$fp>> = f_seeds
            .iter()
            .map(fast_ml_dsa::SigningKey::from_seed)
            .collect();
        #[allow(deprecated)]
        let f_sk_bytes: Vec<_> = f_sks.iter().map(|sk| sk.expanded_key().to_expanded()).collect();
        let f_vks: Vec<fast_ml_dsa::VerifyingKey<fast_ml_dsa::$fp>> = f_sks
            .iter()
            .map(|sk| fast_ml_dsa::Keypair::verifying_key(sk))
            .collect();
        let f_vk_bytes: Vec<_> = f_vks.iter().map(|vk| vk.encode()).collect();
        let f_sigs: Vec<fast_ml_dsa::Signature<fast_ml_dsa::$fp>> = (0..CORPUS_LEN)
            .map(|i| {
                f_sks[i]
                    .expanded_key()
                    .sign_deterministic(&$msgs[i], &$ctxs[i])
                    .unwrap()
            })
            .collect();
        let f_sig_bytes: Vec<_> = f_sigs.iter().map(|s| s.encode()).collect();

        // Prepare ml-dsa 0.1.3 fixtures
        let m_seeds: Vec<ml_dsa::Seed> = $seeds.iter().map(|s| ml_dsa::Seed::from(*s)).collect();
        let m_sks: Vec<ml_dsa::SigningKey<ml_dsa::$mp>> =
            m_seeds.iter().map(ml_dsa::SigningKey::from_seed).collect();
        #[allow(deprecated)]
        let m_sk_bytes: Vec<_> = m_sks.iter().map(|sk| sk.expanded_key().to_expanded()).collect();
        let m_vks: Vec<ml_dsa::VerifyingKey<ml_dsa::$mp>> = m_sks
            .iter()
            .map(|sk| ml_dsa::Keypair::verifying_key(sk))
            .collect();
        let m_vk_bytes: Vec<_> = m_vks.iter().map(|vk| vk.encode()).collect();
        let m_sigs: Vec<ml_dsa::Signature<ml_dsa::$mp>> = (0..CORPUS_LEN)
            .map(|i| {
                m_sks[i]
                    .expanded_key()
                    .sign_deterministic(&$msgs[i], &$ctxs[i])
                    .unwrap()
            })
            .collect();
        let m_sig_bytes: Vec<_> = m_sigs.iter().map(|s| s.encode()).collect();

        // Prepare libcrux fixtures
        let l_kps: Vec<_> = $seeds
            .iter()
            .map(|s| libcrux_ml_dsa::$lc::generate_key_pair(*s))
            .collect();
        let l_sigs: Vec<_> = (0..CORPUS_LEN)
            .map(|i| {
                libcrux_ml_dsa::$lc::sign(&l_kps[i].signing_key, &$msgs[i], &$ctxs[i], [0u8; 32])
                    .unwrap()
            })
            .collect();

        // Sanity parity check
        assert_eq!(f_vk_bytes[0].as_slice(), m_vk_bytes[0].as_slice());
        assert_eq!(f_vk_bytes[0].as_slice(), l_kps[0].verification_key.as_ref());
        assert_eq!(f_sig_bytes[0].as_slice(), m_sig_bytes[0].as_slice());
        assert_eq!(f_sig_bytes[0].as_slice(), l_sigs[0].as_ref());

        // Benchmarks
        let f_kg = bench_op(
            |i| {
                black_box(fast_ml_dsa::SigningKey::<fast_ml_dsa::$fp>::from_seed(
                    &f_seeds[i % CORPUS_LEN],
                ));
            },
            1,
        );
        let m_kg = bench_op(
            |i| {
                black_box(ml_dsa::SigningKey::<ml_dsa::$mp>::from_seed(
                    &m_seeds[i % CORPUS_LEN],
                ));
            },
            1,
        );
        let l_kg = bench_op(
            |i| {
                black_box(libcrux_ml_dsa::$lc::generate_key_pair(
                    $seeds[i % CORPUS_LEN],
                ));
            },
            1,
        );
        print_row("keygen_from_seed", f_kg, m_kg, Some(l_kg));

        let f_kge = bench_op(
            |i| {
                black_box(
                    fast_ml_dsa::SigningKey::<fast_ml_dsa::$fp>::generate_keypair_encoded(
                        &f_seeds[i % CORPUS_LEN],
                    ),
                );
            },
            1,
        );
        #[allow(deprecated)]
        let m_kge = bench_op(
            |i| {
                let kp = ml_dsa::SigningKey::<ml_dsa::$mp>::from_seed(&m_seeds[i % CORPUS_LEN]);
                black_box((
                    kp.expanded_key().to_expanded(),
                    ml_dsa::Keypair::verifying_key(&kp).encode(),
                ));
            },
            1,
        );
        print_row("keygen_encoded", f_kge, m_kge, Some(l_kg));

        let f_sw = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    black_box(
                        f_sks[i]
                            .expanded_key()
                            .sign_deterministic(&$msgs[i], &$ctxs[i])
                            .unwrap(),
                    );
                }
            },
            CORPUS_LEN,
        );
        let m_sw = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    black_box(
                        m_sks[i]
                            .expanded_key()
                            .sign_deterministic(&$msgs[i], &$ctxs[i])
                            .unwrap(),
                    );
                }
            },
            CORPUS_LEN,
        );
        print_row("sign_warm (64-avg)", f_sw, m_sw, None);

        #[allow(deprecated)]
        let f_sc = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let sk =
                        fast_ml_dsa::ExpandedSigningKey::<fast_ml_dsa::$fp>::from_expanded(
                            &f_sk_bytes[i],
                        );
                    black_box(sk.sign_deterministic(&$msgs[i], &$ctxs[i]).unwrap());
                }
            },
            CORPUS_LEN,
        );
        #[allow(deprecated)]
        let m_sc = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let sk = ml_dsa::ExpandedSigningKey::<ml_dsa::$mp>::from_expanded(
                        &m_sk_bytes[i],
                    );
                    black_box(sk.sign_deterministic(&$msgs[i], &$ctxs[i]).unwrap());
                }
            },
            CORPUS_LEN,
        );
        let l_sc = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    black_box(
                        libcrux_ml_dsa::$lc::sign(
                            &l_kps[i].signing_key,
                            &$msgs[i],
                            &$ctxs[i],
                            [0u8; 32],
                        )
                        .unwrap(),
                    );
                }
            },
            CORPUS_LEN,
        );
        print_row("sign_cold_expanded", f_sc, m_sc, Some(l_sc));

        let f_scs = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    black_box(
                        fast_ml_dsa::SigningKey::<fast_ml_dsa::$fp>::sign_from_seed(
                            &f_seeds[i],
                            &$msgs[i],
                            &$ctxs[i],
                            &fast_ml_dsa::B32::default(),
                        )
                        .unwrap(),
                    );
                }
            },
            CORPUS_LEN,
        );
        let m_scs = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let sk = ml_dsa::SigningKey::<ml_dsa::$mp>::from_seed(&m_seeds[i]);
                    black_box(
                        sk.expanded_key()
                            .sign_deterministic(&$msgs[i], &$ctxs[i])
                            .unwrap(),
                    );
                }
            },
            CORPUS_LEN,
        );
        print_row("sign_cold_from_seed", f_scs, m_scs, None);

        let f_vw = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    black_box(f_vks[i].verify_with_context(&$msgs[i], &$ctxs[i], &f_sigs[i]));
                }
            },
            CORPUS_LEN,
        );
        let m_vw = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    black_box(m_vks[i].verify_with_context(&$msgs[i], &$ctxs[i], &m_sigs[i]));
                }
            },
            CORPUS_LEN,
        );
        print_row("verify_warm (64-avg)", f_vw, m_vw, None);

        let f_vc_stream = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    black_box(
                        fast_ml_dsa::VerifyingKey::<fast_ml_dsa::$fp>::verify_encoded(
                            &f_vk_bytes[i],
                            &$msgs[i],
                            &$ctxs[i],
                            &f_sig_bytes[i],
                        ),
                    );
                }
            },
            CORPUS_LEN,
        );
        let m_vc = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let vk = ml_dsa::VerifyingKey::<ml_dsa::$mp>::decode(&m_vk_bytes[i]);
                    let sig = ml_dsa::Signature::<ml_dsa::$mp>::decode(&m_sig_bytes[i]).unwrap();
                    black_box(vk.verify_with_context(&$msgs[i], &$ctxs[i], &sig));
                }
            },
            CORPUS_LEN,
        );
        let l_vc = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let _ = black_box(libcrux_ml_dsa::$lc::verify(
                        &l_kps[i].verification_key,
                        &$msgs[i],
                        &$ctxs[i],
                        &l_sigs[i],
                    ));
                }
            },
            CORPUS_LEN,
        );
        print_row("verify_cold_stream", f_vc_stream, m_vc, Some(l_vc));

        let f_vc_dec = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let vk = fast_ml_dsa::VerifyingKey::<fast_ml_dsa::$fp>::decode(&f_vk_bytes[i]);
                    let sig =
                        fast_ml_dsa::Signature::<fast_ml_dsa::$fp>::decode(&f_sig_bytes[i])
                            .unwrap();
                    black_box(vk.verify_with_context(&$msgs[i], &$ctxs[i], &sig));
                }
            },
            CORPUS_LEN,
        );
        print_row("verify_cold_decode", f_vc_dec, m_vc, Some(l_vc));

        let f_vkd = bench_op(
            |i| {
                black_box(fast_ml_dsa::VerifyingKey::<fast_ml_dsa::$fp>::decode(
                    &f_vk_bytes[i % CORPUS_LEN],
                ));
            },
            1,
        );
        let m_vkd = bench_op(
            |i| {
                black_box(ml_dsa::VerifyingKey::<ml_dsa::$mp>::decode(
                    &m_vk_bytes[i % CORPUS_LEN],
                ));
            },
            1,
        );
        print_row("vk_decode", f_vkd, m_vkd, None);

        let f_se = bench_op(
            |i| {
                black_box(f_sigs[i % CORPUS_LEN].encode());
            },
            1,
        );
        let m_se = bench_op(
            |i| {
                black_box(m_sigs[i % CORPUS_LEN].encode());
            },
            1,
        );
        print_row("sig_encode", f_se, m_se, None);

        let f_sd = bench_op(
            |i| {
                black_box(
                    fast_ml_dsa::Signature::<fast_ml_dsa::$fp>::decode(
                        &f_sig_bytes[i % CORPUS_LEN],
                    )
                    .unwrap(),
                );
            },
            1,
        );
        let m_sd = bench_op(
            |i| {
                black_box(
                    ml_dsa::Signature::<ml_dsa::$mp>::decode(&m_sig_bytes[i % CORPUS_LEN]).unwrap(),
                );
            },
            1,
        );
        print_row("sig_decode", f_sd, m_sd, None);

        let f_rt = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let kp = fast_ml_dsa::SigningKey::<fast_ml_dsa::$fp>::from_seed(&f_seeds[i]);
                    let sig = kp
                        .expanded_key()
                        .sign_deterministic(&$msgs[i], &$ctxs[i])
                        .unwrap();
                    let vk = fast_ml_dsa::Keypair::verifying_key(&kp);
                    black_box(vk.verify_with_context(&$msgs[i], &$ctxs[i], &sig));
                }
            },
            CORPUS_LEN,
        );
        let m_rt = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let kp = ml_dsa::SigningKey::<ml_dsa::$mp>::from_seed(&m_seeds[i]);
                    let sig = kp
                        .expanded_key()
                        .sign_deterministic(&$msgs[i], &$ctxs[i])
                        .unwrap();
                    let vk = ml_dsa::Keypair::verifying_key(&kp);
                    black_box(vk.verify_with_context(&$msgs[i], &$ctxs[i], &sig));
                }
            },
            CORPUS_LEN,
        );
        print_row("round_trip (64-avg)", f_rt, m_rt, None);
    }};
}

fn main() {
    println!("=== fast-ml-dsa Benchmark ===");
    println!("feature simd       : {}", cfg!(feature = "simd"));
    println!("compile avx2       : {}", cfg!(target_feature = "avx2"));
    println!("compile avx512f    : {}", cfg!(target_feature = "avx512f"));
    #[cfg(target_arch = "x86_64")]
    {
        println!("runtime avx2       : {}", std::is_x86_feature_detected!("avx2"));
        println!("runtime avx512f    : {}", std::is_x86_feature_detected!("avx512f"));
        println!("runtime avx512vl   : {}", std::is_x86_feature_detected!("avx512vl"));
        println!("runtime avx512dq   : {}", std::is_x86_feature_detected!("avx512dq"));
        println!("runtime avx512bw   : {}", std::is_x86_feature_detected!("avx512bw"));
    }

    let seeds: [[u8; 32]; CORPUS_LEN] =
        core::array::from_fn(|i| make_bytes::<32>(0x9e37_79b9_7f4a_7c15, i));
    let msgs: [[u8; 64]; CORPUS_LEN] =
        core::array::from_fn(|i| make_bytes::<64>(0x1234_5678_9abc_def0, i));
    let ctxs: [[u8; 16]; CORPUS_LEN] =
        core::array::from_fn(|i| make_bytes::<16>(0xfedc_ba98_7654_3210, i));

    let _ = bench_param!("ML-DSA-44", MlDsa44, MlDsa44, ml_dsa_44, seeds, msgs, ctxs);
    let _ = bench_param!("ML-DSA-65", MlDsa65, MlDsa65, ml_dsa_65, seeds, msgs, ctxs);
    let _ = bench_param!("ML-DSA-87", MlDsa87, MlDsa87, ml_dsa_87, seeds, msgs, ctxs);
}
