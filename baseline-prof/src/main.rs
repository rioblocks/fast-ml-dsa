use hybrid_array::{Array, typenum::U256};
use instrumented_ml_dsa::prof;
use ml_dsa::{
    ExpandedSigningKey, Keypair, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, Signature,
    SigningKey, VerifyingKey,
};
use module_lattice::montgomery::{self, MontgomeryField, Params, Zetas};
use shake::{ExtendableOutput, Shake128, Shake256, Update, XofReader};
use std::hint::black_box;
use std::time::{Duration, Instant};

const CORPUS_LEN: usize = 64;

#[derive(Clone, Copy)]
struct Stats {
    median_us: f64,
    mean_us: f64,
    p95_us: f64,
    ops_per_sec: f64,
}

fn measure_cycles_per_us() -> f64 {
    let mut best_cpm = 0.0f64;
    for _ in 0..3 {
        let t0 = Instant::now();
        let c0 = prof::rdtsc();
        let mut x = 1u64;
        while t0.elapsed() < Duration::from_millis(40) {
            for _ in 0..10_000 {
                x = black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
            }
        }
        let c1 = prof::rdtsc();
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        black_box(x);
        let cpu = (c1 - c0) as f64 / elapsed_us;
        if cpu > best_cpm {
            best_cpm = cpu;
        }
    }
    best_cpm
}

fn bench_op(mut f: impl FnMut(usize), items_per_pass: usize) -> Stats {
    // Warmup >= 80ms
    let warm_start = Instant::now();
    let mut wi = 0usize;
    while warm_start.elapsed() < Duration::from_millis(80) {
        f(wi);
        wi += 1;
    }

    // Calibrate inner batch count so each sample >= ~4ms
    let cal_start = Instant::now();
    let mut cal_iters = 0usize;
    while cal_start.elapsed() < Duration::from_millis(4) {
        f(cal_iters);
        cal_iters += 1;
    }
    let batch = cal_iters.max(1);

    let mut samples_us = Vec::with_capacity(50);
    let mut idx = 0usize;
    for _ in 0..50 {
        let t0 = Instant::now();
        for _ in 0..batch {
            f(idx);
            idx = idx.wrapping_add(1);
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let per_item = elapsed_us / (batch * items_per_pass) as f64;
        samples_us.push(per_item);
    }
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let mean_us = samples_us.iter().sum::<f64>() / samples_us.len() as f64;
    let median_us = samples_us[samples_us.len() / 2];
    let p95_idx = ((samples_us.len() as f64) * 0.95).ceil() as usize - 1;
    let p95_us = samples_us[p95_idx.min(samples_us.len() - 1)];
    Stats {
        median_us,
        mean_us,
        p95_us,
        ops_per_sec: 1e6 / median_us,
    }
}

fn print_bench(label: &str, s: Stats) {
    println!(
        "  {:<26} med {:>9.2} us | mean {:>9.2} us | p95 {:>9.2} us | {:>10.0} op/s",
        label, s.median_us, s.mean_us, s.p95_us, s.ops_per_sec
    );
}

fn make_seed(i: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut x = (i as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    for chunk in out.chunks_exact_mut(8) {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    out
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
        let len = chunk.len();
        chunk.copy_from_slice(&b[..len]);
    }
    out
}

fn make_vec(tag: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = tag;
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

#[derive(Clone, Copy)]
struct MacroResult {
    keygen_from_seed: Stats,
    keygen_full_upstream: Stats,
    sign_warm: Stats,
    sign_warm_encode: Stats,
    sign_cold_expanded: Stats,
    sign_cold_seed: Stats,
    verify_warm: Stats,
    verify_cold_wire: Stats,
    vk_decode: Stats,
    sig_encode: Stats,
    sig_decode: Stats,
    round_trip: Stats,
}

#[allow(deprecated)]
fn run_macro_suite<P: MlDsaParams>(
    name: &str,
    seeds: &[[u8; 32]; CORPUS_LEN],
    msgs: &[[u8; 64]; CORPUS_LEN],
    ctxs: &[[u8; 16]; CORPUS_LEN],
) -> MacroResult {
    println!("\n=== Section A: Unmodified ml-dsa 0.1.3 — {} ===", name);
    let seed_arrs: Vec<Seed> = seeds.iter().map(|s| Seed::from(*s)).collect();
    let sks: Vec<SigningKey<P>> = seed_arrs.iter().map(SigningKey::<P>::from_seed).collect();
    let sk_bytes: Vec<_> = sks.iter().map(|sk| sk.expanded_key().to_expanded()).collect();
    let vks: Vec<VerifyingKey<P>> = sks.iter().map(|sk| sk.verifying_key()).collect();
    let vk_bytes: Vec<_> = vks.iter().map(|vk| vk.encode()).collect();
    let sigs: Vec<Signature<P>> = (0..CORPUS_LEN)
        .map(|i| {
            sks[i]
                .expanded_key()
                .sign_deterministic(&msgs[i], &ctxs[i])
                .unwrap()
        })
        .collect();
    let sig_bytes: Vec<_> = sigs.iter().map(|sig| sig.encode()).collect();

    // Sanity check
    for i in 0..CORPUS_LEN {
        assert!(vks[i].verify_with_context(&msgs[i], &ctxs[i], &sigs[i]));
    }

    let keygen_from_seed = bench_op(
        |i| {
            let k = SigningKey::<P>::from_seed(&seed_arrs[i % CORPUS_LEN]);
            black_box(k);
        },
        1,
    );
    print_bench("keygen_from_seed", keygen_from_seed);

    let keygen_full_upstream = bench_op(
        |i| {
            let kp = SigningKey::<P>::from_seed(&seed_arrs[i % CORPUS_LEN]);
            let skb = kp.expanded_key().to_expanded();
            let vkb = kp.verifying_key().encode();
            black_box((skb, vkb));
        },
        1,
    );
    print_bench("keygen_full_upstream", keygen_full_upstream);

    let sign_warm = bench_op(
        |_| {
            for i in 0..CORPUS_LEN {
                let s = sks[i]
                    .expanded_key()
                    .sign_deterministic(&msgs[i], &ctxs[i])
                    .unwrap();
                black_box(s);
            }
        },
        CORPUS_LEN,
    );
    print_bench("sign_warm (64-msg avg)", sign_warm);

    let sign_warm_encode = bench_op(
        |_| {
            for i in 0..CORPUS_LEN {
                let s = sks[i]
                    .expanded_key()
                    .sign_deterministic(&msgs[i], &ctxs[i])
                    .unwrap();
                let b = s.encode();
                black_box(b);
            }
        },
        CORPUS_LEN,
    );
    print_bench("sign_warm_and_encode", sign_warm_encode);

    let sign_cold_expanded = bench_op(
        |_| {
            for i in 0..CORPUS_LEN {
                let sk = ExpandedSigningKey::<P>::from_expanded(&sk_bytes[i]);
                let s = sk.sign_deterministic(&msgs[i], &ctxs[i]).unwrap();
                black_box(s);
            }
        },
        CORPUS_LEN,
    );
    print_bench("sign_cold_from_expanded", sign_cold_expanded);

    let sign_cold_seed = bench_op(
        |_| {
            for i in 0..CORPUS_LEN {
                let sk = SigningKey::<P>::from_seed(&seed_arrs[i]);
                let s = sk
                    .expanded_key()
                    .sign_deterministic(&msgs[i], &ctxs[i])
                    .unwrap();
                black_box(s);
            }
        },
        CORPUS_LEN,
    );
    print_bench("sign_cold_from_seed", sign_cold_seed);

    let verify_warm = bench_op(
        |_| {
            for i in 0..CORPUS_LEN {
                let ok = vks[i].verify_with_context(&msgs[i], &ctxs[i], &sigs[i]);
                black_box(ok);
            }
        },
        CORPUS_LEN,
    );
    print_bench("verify_warm (64-msg avg)", verify_warm);

    let verify_cold_wire = bench_op(
        |_| {
            for i in 0..CORPUS_LEN {
                let vk = VerifyingKey::<P>::decode(&vk_bytes[i]);
                let sig = Signature::<P>::decode(&sig_bytes[i]).unwrap();
                let ok = vk.verify_with_context(&msgs[i], &ctxs[i], &sig);
                black_box(ok);
            }
        },
        CORPUS_LEN,
    );
    print_bench("verify_cold_wire", verify_cold_wire);

    let vk_decode = bench_op(
        |i| {
            let vk = VerifyingKey::<P>::decode(&vk_bytes[i % CORPUS_LEN]);
            black_box(vk);
        },
        1,
    );
    print_bench("vk_decode", vk_decode);

    let sig_encode = bench_op(
        |i| {
            let b = sigs[i % CORPUS_LEN].encode();
            black_box(b);
        },
        1,
    );
    print_bench("sig_encode", sig_encode);

    let sig_decode = bench_op(
        |i| {
            let s = Signature::<P>::decode(&sig_bytes[i % CORPUS_LEN]).unwrap();
            black_box(s);
        },
        1,
    );
    print_bench("sig_decode", sig_decode);

    let round_trip = bench_op(
        |_| {
            for i in 0..CORPUS_LEN {
                let kp = SigningKey::<P>::from_seed(&seed_arrs[i]);
                let sig = kp
                    .expanded_key()
                    .sign_deterministic(&msgs[i], &ctxs[i])
                    .unwrap();
                let ok = kp.verifying_key().verify_with_context(&msgs[i], &ctxs[i], &sig);
                black_box(ok);
            }
        },
        CORPUS_LEN,
    );
    print_bench("round_trip (64-msg avg)", round_trip);

    MacroResult {
        keygen_from_seed,
        keygen_full_upstream,
        sign_warm,
        sign_warm_encode,
        sign_cold_expanded,
        sign_cold_seed,
        verify_warm,
        verify_cold_wire,
        vk_decode,
        sig_encode,
        sig_decode,
        round_trip,
    }
}

fn run_msg_size_sensitivity(seed: &[u8; 32], ctx: &[u8; 16]) {
    println!("\n=== Section B: Message Size Sensitivity (MlDsa65 warm) ===");
    let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*seed));
    let vk = sk.verifying_key();
    for (label, len) in [("64 B", 64usize), ("4 KB", 4096usize), ("64 KB", 65536usize)] {
        let msg = make_vec(0xdead_beef_cafe_babe ^ len as u64, len);
        let sig = sk.expanded_key().sign_deterministic(&msg, ctx).unwrap();
        let s_sign = bench_op(
            |_| {
                let s = sk.expanded_key().sign_deterministic(&msg, ctx).unwrap();
                black_box(s);
            },
            1,
        );
        let s_ver = bench_op(
            |_| {
                let ok = vk.verify_with_context(&msg, ctx, &sig);
                black_box(ok);
            },
            1,
        );
        println!("  [{}]", label);
        print_bench("sign_warm", s_sign);
        print_bench("verify_warm", s_ver);
    }
}

fn print_phase_row(label: &str, total_cyc: u64, calls: u64, denom_cyc: u64, cpm: f64) {
    let avg_cyc = total_cyc as f64 / calls.max(1) as f64;
    let avg_us = avg_cyc / cpm;
    let pct = if denom_cyc > 0 {
        100.0 * total_cyc as f64 / denom_cyc as f64
    } else {
        0.0
    };
    println!(
        "  {:<28} {:>9.2} us | {:>10.0} cyc | {:>6.2}%",
        label, avg_us, avg_cyc, pct
    );
}

fn run_phase_profile<P: instrumented_ml_dsa::MlDsaParams>(
    name: &str,
    seeds: &[[u8; 32]; CORPUS_LEN],
    msgs: &[[u8; 64]; CORPUS_LEN],
    ctxs: &[[u8; 16]; CORPUS_LEN],
    cpm: f64,
    baseline: MacroResult,
) {
    use instrumented_ml_dsa::{
        Seed as ISeed, Signature as ISig, SigningKey as ISk, VerifyingKey as IVk,
    };

    println!("\n=== Section C: Phase Attribution — {} ===", name);
    let seed_arrs: Vec<ISeed> = seeds.iter().map(|s| ISeed::from(*s)).collect();

    // Warmup
    prof::set_enabled(false);
    let sks: Vec<ISk<P>> = seed_arrs.iter().map(ISk::<P>::from_seed).collect();
    let vks: Vec<IVk<P>> = sks
        .iter()
        .map(|sk| <ISk<P> as instrumented_ml_dsa::Keypair>::verifying_key(sk))
        .collect();
    let vk_bytes: Vec<_> = vks.iter().map(|vk| vk.encode()).collect();
    let sigs: Vec<ISig<P>> = (0..CORPUS_LEN)
        .map(|i| {
            sks[i]
                .expanded_key()
                .sign_deterministic(&msgs[i], &ctxs[i])
                .unwrap()
        })
        .collect();
    let sig_bytes: Vec<_> = sigs.iter().map(|sig| sig.encode()).collect();

    // Profile KeyGen (4 passes over 64 seeds = 256 calls)
    prof::reset();
    let kg_passes = 4;
    let t_kg = Instant::now();
    for _ in 0..kg_passes {
        for s in &seed_arrs {
            black_box(ISk::<P>::from_seed(s));
        }
    }
    let kg_wall_us = t_kg.elapsed().as_secs_f64() * 1e6 / (kg_passes * CORPUS_LEN) as f64;
    let st_kg = prof::snapshot();

    // Profile Sign (4 passes over 64 items = 256 signatures)
    prof::reset();
    let sign_passes = 4;
    let t_sg = Instant::now();
    for _ in 0..sign_passes {
        for i in 0..CORPUS_LEN {
            let s = sks[i]
                .expanded_key()
                .sign_deterministic(&msgs[i], &ctxs[i])
                .unwrap();
            black_box(s);
        }
    }
    let sg_wall_us = t_sg.elapsed().as_secs_f64() * 1e6 / (sign_passes * CORPUS_LEN) as f64;
    let st_sg = prof::snapshot();

    // Profile Verify (16 passes over 64 items = 1024 verifies)
    prof::reset();
    let ver_passes = 16;
    let t_vr = Instant::now();
    for _ in 0..ver_passes {
        for i in 0..CORPUS_LEN {
            black_box(vks[i].verify_with_context(&msgs[i], &ctxs[i], &sigs[i]));
        }
    }
    let vr_wall_us = t_vr.elapsed().as_secs_f64() * 1e6 / (ver_passes * CORPUS_LEN) as f64;
    let st_vr = prof::snapshot();

    // Profile VK Decode (8 passes)
    prof::reset();
    let vkd_passes = 8;
    for _ in 0..vkd_passes {
        for b in &vk_bytes {
            black_box(IVk::<P>::decode(b));
        }
    }
    let st_vkd = prof::snapshot();

    // Profile Sig Encode (32 passes)
    prof::reset();
    let se_passes = 32;
    for _ in 0..se_passes {
        for s in &sigs {
            black_box(s.encode());
        }
    }
    let st_se = prof::snapshot();

    // Profile Sig Decode (32 passes)
    prof::reset();
    let sd_passes = 32;
    for _ in 0..sd_passes {
        for b in &sig_bytes {
            black_box(ISig::<P>::decode(b).unwrap());
        }
    }
    let st_sd = prof::snapshot();
    prof::set_enabled(false);

    println!(
        "  Instrumentation overhead check (wall vs unmodified mean): KG {:+.1}% | Sign {:+.1}% | Verify {:+.1}%",
        100.0 * (kg_wall_us / baseline.keygen_from_seed.mean_us - 1.0),
        100.0 * (sg_wall_us / baseline.sign_warm.mean_us - 1.0),
        100.0 * (vr_wall_us / baseline.verify_warm.mean_us - 1.0),
    );

    println!("\n  [KeyGen — {} calls, wall {:.2} us]", st_kg.kg_calls, kg_wall_us);
    let kg_sum = st_kg.kg_seed_hash
        + st_kg.kg_expand_a
        + st_kg.kg_expand_s
        + st_kg.kg_s1_ntt
        + st_kg.kg_mat_vec
        + st_kg.kg_inv_ntt_add
        + st_kg.kg_power2round
        + st_kg.kg_pk_encode_tr
        + st_kg.kg_vk_precompute
        + st_kg.kg_sk_precompute;
    print_phase_row("kg_seed_hash", st_kg.kg_seed_hash, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_expand_a", st_kg.kg_expand_a, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_expand_s", st_kg.kg_expand_s, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_s1_ntt", st_kg.kg_s1_ntt, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_mat_vec (A*s1)", st_kg.kg_mat_vec, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_inv_ntt_add", st_kg.kg_inv_ntt_add, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_power2round", st_kg.kg_power2round, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_pk_encode_tr", st_kg.kg_pk_encode_tr, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_vk_precompute*", st_kg.kg_vk_precompute, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_sk_precompute", st_kg.kg_sk_precompute, st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("kg_unaccounted", st_kg.kg_total.saturating_sub(kg_sum), st_kg.kg_calls, st_kg.kg_total, cpm);
    print_phase_row("KG TOTAL", st_kg.kg_total, st_kg.kg_calls, st_kg.kg_total, cpm);

    let avg_att = st_sg.sign_attempts as f64 / st_sg.sign_calls as f64;
    let total_rej =
        st_sg.sign_reject_z + st_sg.sign_reject_r0 + st_sg.sign_reject_ct0 + st_sg.sign_reject_hint;
    println!(
        "\n  [Sign — {} calls, {} attempts (avg {:.2}, min {}, max {}), rejections {} ({:.1}% z, {:.1}% r0, {:.1}% ct0, {:.1}% hint), wall {:.2} us]",
        st_sg.sign_calls,
        st_sg.sign_attempts,
        avg_att,
        st_sg.sign_attempts_min,
        st_sg.sign_attempts_max,
        total_rej,
        100.0 * st_sg.sign_reject_z as f64 / total_rej.max(1) as f64,
        100.0 * st_sg.sign_reject_r0 as f64 / total_rej.max(1) as f64,
        100.0 * st_sg.sign_reject_ct0 as f64 / total_rej.max(1) as f64,
        100.0 * st_sg.sign_reject_hint as f64 / total_rej.max(1) as f64,
        sg_wall_us,
    );
    let sg_sum = st_sg.sign_mu_and_rhopp
        + st_sg.sign_expand_mask_xof
        + st_sg.sign_expand_mask_unpack
        + st_sg.sign_y_ntt
        + st_sg.sign_ay_mat_vec
        + st_sg.sign_w_inv_ntt
        + st_sg.sign_w_high_bits
        + st_sg.sign_encode_w1_c_tilde
        + st_sg.sign_sample_in_ball_ntt
        + st_sg.sign_cs1_z
        + st_sg.sign_cs2_r0
        + st_sg.sign_norm_check_1
        + st_sg.sign_ct0_hint
        + st_sg.sign_norm_check_2
        + st_sg.sign_final_z;
    print_phase_row("sign_mu_and_rhopp", st_sg.sign_mu_and_rhopp, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_expand_mask_xof", st_sg.sign_expand_mask_xof, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_expand_mask_unpack", st_sg.sign_expand_mask_unpack, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_y_ntt", st_sg.sign_y_ntt, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_ay_mat_vec (A*y)", st_sg.sign_ay_mat_vec, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_w_inv_ntt", st_sg.sign_w_inv_ntt, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_w_high_bits", st_sg.sign_w_high_bits, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_encode_w1_c_tilde", st_sg.sign_encode_w1_c_tilde, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_sample_in_ball_ntt", st_sg.sign_sample_in_ball_ntt, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_cs1_z", st_sg.sign_cs1_z, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_cs2_r0", st_sg.sign_cs2_r0, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_norm_check_1", st_sg.sign_norm_check_1, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_ct0_hint", st_sg.sign_ct0_hint, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_norm_check_2", st_sg.sign_norm_check_2, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_final_z", st_sg.sign_final_z, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("sign_unaccounted", st_sg.sign_total.saturating_sub(sg_sum), st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("SIGN TOTAL (per sig)", st_sg.sign_total, st_sg.sign_calls, st_sg.sign_total, cpm);
    print_phase_row("SIGN TOTAL (per attempt)", st_sg.sign_total, st_sg.sign_attempts, st_sg.sign_total, cpm);

    println!("\n  [Verify — {} calls, wall {:.2} us]", st_vr.ver_calls, vr_wall_us);
    let vr_sum = st_vr.ver_mu
        + st_vr.ver_sample_in_ball
        + st_vr.ver_z_c_ntt
        + st_vr.ver_az_mat_vec
        + st_vr.ver_ct1_sub_invntt
        + st_vr.ver_use_hint
        + st_vr.ver_encode_w1_hash;
    print_phase_row("ver_mu", st_vr.ver_mu, st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("ver_sample_in_ball", st_vr.ver_sample_in_ball, st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("ver_z_c_ntt", st_vr.ver_z_c_ntt, st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("ver_az_mat_vec (A*z)", st_vr.ver_az_mat_vec, st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("ver_ct1_sub_invntt", st_vr.ver_ct1_sub_invntt, st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("ver_use_hint", st_vr.ver_use_hint, st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("ver_encode_w1_hash", st_vr.ver_encode_w1_hash, st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("ver_unaccounted", st_vr.ver_total.saturating_sub(vr_sum), st_vr.ver_calls, st_vr.ver_total, cpm);
    print_phase_row("VERIFY TOTAL", st_vr.ver_total, st_vr.ver_calls, st_vr.ver_total, cpm);

    println!("\n  [VK Decode — {} calls]", st_vkd.vk_dec_calls);
    print_phase_row("vk_dec_t1", st_vkd.vk_dec_t1, st_vkd.vk_dec_calls, st_vkd.vk_dec_total, cpm);
    print_phase_row("vk_dec_expand_a", st_vkd.vk_dec_expand_a, st_vkd.vk_dec_calls, st_vkd.vk_dec_total, cpm);
    print_phase_row("vk_dec_t1_2d_ntt", st_vkd.vk_dec_t1_2d_ntt, st_vkd.vk_dec_calls, st_vkd.vk_dec_total, cpm);
    print_phase_row("vk_dec_tr", st_vkd.vk_dec_tr, st_vkd.vk_dec_calls, st_vkd.vk_dec_total, cpm);
    print_phase_row("VK DECODE TOTAL", st_vkd.vk_dec_total, st_vkd.vk_dec_calls, st_vkd.vk_dec_total, cpm);

    println!("\n  [Sig Encode — {} calls]", st_se.sig_enc_calls);
    print_phase_row("sig_enc_z", st_se.sig_enc_z, st_se.sig_enc_calls, st_se.sig_enc_total, cpm);
    print_phase_row("sig_enc_hint", st_se.sig_enc_hint, st_se.sig_enc_calls, st_se.sig_enc_total, cpm);
    print_phase_row("sig_enc_concat", st_se.sig_enc_concat, st_se.sig_enc_calls, st_se.sig_enc_total, cpm);
    print_phase_row("SIG ENCODE TOTAL", st_se.sig_enc_total, st_se.sig_enc_calls, st_se.sig_enc_total, cpm);

    println!("\n  [Sig Decode — {} calls]", st_sd.sig_dec_calls);
    print_phase_row("sig_dec_z", st_sd.sig_dec_z, st_sd.sig_dec_calls, st_sd.sig_dec_total, cpm);
    print_phase_row("sig_dec_hint", st_sd.sig_dec_hint, st_sd.sig_dec_calls, st_sd.sig_dec_total, cpm);
    print_phase_row("sig_dec_norm", st_sd.sig_dec_norm, st_sd.sig_dec_calls, st_sd.sig_dec_total, cpm);
    print_phase_row("SIG DECODE TOTAL", st_sd.sig_dec_total, st_sd.sig_dec_calls, st_sd.sig_dec_total, cpm);
}

// Field matching ml-dsa for Section D primitive microbenchmarks
module_lattice::define_field!(DsaField, u32, u64, u128, 8_380_417);
impl MontgomeryField for DsaField {
    type Lane = i32;
    const MONTGOMERY: Params<i32> = Params::<i32>::new(8_380_417);
    fn reduce(a: i32) -> i32 {
        let t = (a + (1 << 22)) >> 23;
        a - montgomery::wrapping_mul_u32(t.cast_unsigned(), 8_380_417).cast_signed()
    }
}
impl module_lattice::MultiplyNtt for DsaField {
    fn multiply_ntt(
        lhs: &module_lattice::NttPolynomial<Self>,
        rhs: &module_lattice::NttPolynomial<Self>,
    ) -> module_lattice::NttPolynomial<Self> {
        montgomery::pointwise_multiply_accumulate(
            core::slice::from_ref(lhs),
            core::slice::from_ref(rhs),
        )
    }
}
impl module_lattice::FullySplitNtt for DsaField {}
const DSA_ZETAS: Zetas<i32, 256> = Zetas::<i32, 256>::new(DsaField::MONTGOMERY, 1753);

fn run_primitive_microbenches() {
    println!("\n=== Section D: Primitive Microbenchmarks (module-lattice 0.2.7 + shake 0.1.0) ===");
    let poly_elems: Array<module_lattice::Elem<DsaField>, U256> =
        Array::from_fn(|i| module_lattice::Elem::new(((i as u32) * 12345 + 7) % 8_380_417));
    let ntt_poly = module_lattice::NttPolynomial::new(montgomery::ntt(&poly_elems, &DSA_ZETAS));

    print_bench(
        "ntt (1 poly)",
        bench_op(
            |_| {
                let r = montgomery::ntt(black_box(&poly_elems), &DSA_ZETAS);
                black_box(r);
            },
            1,
        ),
    );
    print_bench(
        "ntt_inverse (1 poly)",
        bench_op(
            |_| {
                let r = montgomery::ntt_inverse(black_box(&ntt_poly.0), &DSA_ZETAS);
                black_box(r);
            },
            1,
        ),
    );

    let vec_a: Vec<module_lattice::NttPolynomial<DsaField>> =
        (0..7).map(|_| ntt_poly.clone()).collect();
    let vec_b: Vec<module_lattice::NttPolynomial<DsaField>> =
        (0..7).map(|_| ntt_poly.clone()).collect();
    for len in [1usize, 4, 5, 7] {
        let label = format!("pw_mul_acc (len={})", len);
        print_bench(
            &label,
            bench_op(
                |_| {
                    let r = montgomery::pointwise_multiply_accumulate(
                        black_box(&vec_a[..len]),
                        black_box(&vec_b[..len]),
                    );
                    black_box(r);
                },
                1,
            ),
        );
    }

    let in34 = [0x42u8; 34];
    let in66 = [0x55u8; 66];
    let in1952 = [0x77u8; 1952];

    print_bench(
        "SHAKE128 34B -> 840B",
        bench_op(
            |_| {
                let mut h = Shake128::default();
                h.update(black_box(&in34));
                let mut out = [0u8; 840];
                h.finalize_xof().read(&mut out);
                black_box(out);
            },
            1,
        ),
    );
    print_bench(
        "SHAKE256 66B -> 640B",
        bench_op(
            |_| {
                let mut h = Shake256::default();
                h.update(black_box(&in66));
                let mut out = [0u8; 640];
                h.finalize_xof().read(&mut out);
                black_box(out);
            },
            1,
        ),
    );
    print_bench(
        "SHAKE256 66B -> 272B",
        bench_op(
            |_| {
                let mut h = Shake256::default();
                h.update(black_box(&in66));
                let mut out = [0u8; 272];
                h.finalize_xof().read(&mut out);
                black_box(out);
            },
            1,
        ),
    );
    print_bench(
        "SHAKE256 66B -> 136B",
        bench_op(
            |_| {
                let mut h = Shake256::default();
                h.update(black_box(&in66));
                let mut out = [0u8; 136];
                h.finalize_xof().read(&mut out);
                black_box(out);
            },
            1,
        ),
    );
    print_bench(
        "SHAKE256 1952B -> 64B",
        bench_op(
            |_| {
                let mut h = Shake256::default();
                h.update(black_box(&in1952));
                let mut out = [0u8; 64];
                h.finalize_xof().read(&mut out);
                black_box(out);
            },
            1,
        ),
    );
}

macro_rules! run_libcrux_param {
    ($name:expr, $mod:ident, $seeds:expr, $msgs:expr, $ctxs:expr, $base:expr) => {{
        let kps: Vec<_> = $seeds
            .iter()
            .map(|s| libcrux_ml_dsa::$mod::generate_key_pair(*s))
            .collect();
        let sigs: Vec<_> = (0..CORPUS_LEN)
            .map(|i| {
                libcrux_ml_dsa::$mod::sign(&kps[i].signing_key, &$msgs[i], &$ctxs[i], [0u8; 32])
                    .unwrap()
            })
            .collect();
        for i in 0..CORPUS_LEN {
            libcrux_ml_dsa::$mod::verify(
                &kps[i].verification_key,
                &$msgs[i],
                &$ctxs[i],
                &sigs[i],
            )
            .unwrap();
        }

        let kg = bench_op(
            |i| {
                let kp = libcrux_ml_dsa::$mod::generate_key_pair($seeds[i % CORPUS_LEN]);
                black_box(kp);
            },
            1,
        );
        let sg = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let s = libcrux_ml_dsa::$mod::sign(
                        &kps[i].signing_key,
                        &$msgs[i],
                        &$ctxs[i],
                        [0u8; 32],
                    )
                    .unwrap();
                    black_box(s);
                }
            },
            CORPUS_LEN,
        );
        let vr = bench_op(
            |_| {
                for i in 0..CORPUS_LEN {
                    let ok = libcrux_ml_dsa::$mod::verify(
                        &kps[i].verification_key,
                        &$msgs[i],
                        &$ctxs[i],
                        &sigs[i],
                    );
                    black_box(ok);
                }
            },
            CORPUS_LEN,
        );

        println!("\n  [{}]", $name);
        print_bench("keygen (libcrux)", kg);
        println!(
            "    -> vs ml-dsa keygen_from_seed: {:.2}x | vs keygen_full_upstream: {:.2}x",
            $base.keygen_from_seed.median_us / kg.median_us,
            $base.keygen_full_upstream.median_us / kg.median_us,
        );
        print_bench("sign cold (libcrux)", sg);
        println!(
            "    -> vs ml-dsa sign_cold_expanded: {:.2}x | vs sign_warm: {:.2}x",
            $base.sign_cold_expanded.median_us / sg.median_us,
            $base.sign_warm.median_us / sg.median_us,
        );
        print_bench("verify cold (libcrux)", vr);
        println!(
            "    -> vs ml-dsa verify_cold_wire: {:.2}x | vs verify_warm: {:.2}x",
            $base.verify_cold_wire.median_us / vr.median_us,
            $base.verify_warm.median_us / vr.median_us,
        );
    }};
}

fn check_parity(seeds: &[[u8; 32]; CORPUS_LEN], msgs: &[[u8; 64]; CORPUS_LEN], ctxs: &[[u8; 16]; CORPUS_LEN]) {
    macro_rules! parity_one {
        ($label:expr, $p:ident, $ip:ident, $lc:ident) => {
            for i in 0..4 {
                let s = Seed::from(seeds[i]);
                let sk = SigningKey::<$p>::from_seed(&s);
                let vk = sk.verifying_key();
                let sig = sk.expanded_key().sign_deterministic(&msgs[i], &ctxs[i]).unwrap();
                assert!(vk.verify_with_context(&msgs[i], &ctxs[i], &sig));

                let is = instrumented_ml_dsa::Seed::from(seeds[i]);
                let isk = instrumented_ml_dsa::SigningKey::<instrumented_ml_dsa::$ip>::from_seed(&is);
                let ivk = <instrumented_ml_dsa::SigningKey<instrumented_ml_dsa::$ip> as instrumented_ml_dsa::Keypair>::verifying_key(&isk);
                let isig = isk.expanded_key().sign_deterministic(&msgs[i], &ctxs[i]).unwrap();
                assert!(ivk.verify_with_context(&msgs[i], &ctxs[i], &isig));

                let lkp = libcrux_ml_dsa::$lc::generate_key_pair(seeds[i]);
                let lsig = libcrux_ml_dsa::$lc::sign(&lkp.signing_key, &msgs[i], &ctxs[i], [0u8; 32]).unwrap();
                libcrux_ml_dsa::$lc::verify(&lkp.verification_key, &msgs[i], &ctxs[i], &lsig).unwrap();

                assert_eq!(vk.encode().as_slice(), ivk.encode().as_slice(), "{} vk ml-dsa vs instrumented", $label);
                assert_eq!(vk.encode().as_slice(), lkp.verification_key.as_ref(), "{} vk ml-dsa vs libcrux", $label);
                assert_eq!(sig.encode().as_slice(), isig.encode().as_slice(), "{} sig ml-dsa vs instrumented", $label);
                assert_eq!(sig.encode().as_slice(), lsig.as_ref(), "{} sig ml-dsa vs libcrux", $label);
            }
            println!("  [OK] {} byte-for-byte parity: ml-dsa 0.1.3 == instrumented == libcrux 0.0.13", $label);
        };
    }

    println!("=== Byte-for-Byte Equivalence Self-Check ===");
    parity_one!("MlDsa44", MlDsa44, MlDsa44, ml_dsa_44);
    parity_one!("MlDsa65", MlDsa65, MlDsa65, ml_dsa_65);
    parity_one!("MlDsa87", MlDsa87, MlDsa87, ml_dsa_87);
}

fn main() {
    println!("=== Environment ===");
    println!("compile-time target_feature avx2   : {}", cfg!(target_feature = "avx2"));
    println!("compile-time target_feature avx512f: {}", cfg!(target_feature = "avx512f"));
    println!("compile-time target_feature bmi2   : {}", cfg!(target_feature = "bmi2"));
    println!("runtime avx2   : {}", std::arch::is_x86_feature_detected!("avx2"));
    println!("runtime avx512f: {}", std::arch::is_x86_feature_detected!("avx512f"));
    println!("runtime avx512vl: {}", std::arch::is_x86_feature_detected!("avx512vl"));
    println!("runtime bmi2   : {}", std::arch::is_x86_feature_detected!("bmi2"));
    let cpm = measure_cycles_per_us();
    println!("calibrated TSC : {:.2} cycles/us ({:.2} GHz)\n", cpm, cpm / 1000.0);

    let seeds: [[u8; 32]; CORPUS_LEN] = core::array::from_fn(make_seed);
    let msgs: [[u8; 64]; CORPUS_LEN] = core::array::from_fn(|i| make_bytes::<64>(0x1234_5678_9abc_def0, i));
    let ctxs: [[u8; 16]; CORPUS_LEN] = core::array::from_fn(|i| make_bytes::<16>(0xfedc_ba98_7654_3210, i));

    check_parity(&seeds, &msgs, &ctxs);

    let base44 = run_macro_suite::<MlDsa44>("MlDsa44", &seeds, &msgs, &ctxs);
    let base65 = run_macro_suite::<MlDsa65>("MlDsa65", &seeds, &msgs, &ctxs);
    let base87 = run_macro_suite::<MlDsa87>("MlDsa87", &seeds, &msgs, &ctxs);

    run_msg_size_sensitivity(&seeds[0], &ctxs[0]);

    run_phase_profile::<instrumented_ml_dsa::MlDsa44>("MlDsa44", &seeds, &msgs, &ctxs, cpm, base44);
    run_phase_profile::<instrumented_ml_dsa::MlDsa65>("MlDsa65", &seeds, &msgs, &ctxs, cpm, base65);
    run_phase_profile::<instrumented_ml_dsa::MlDsa87>("MlDsa87", &seeds, &msgs, &ctxs, cpm, base87);

    run_primitive_microbenches();

    println!("\n=== Section E: SIMD Reference Ceiling (libcrux-ml-dsa 0.0.13) ===");
    run_libcrux_param!("MlDsa44", ml_dsa_44, seeds, msgs, ctxs, base44);
    run_libcrux_param!("MlDsa65", ml_dsa_65, seeds, msgs, ctxs, base65);
    run_libcrux_param!("MlDsa87", ml_dsa_87, seeds, msgs, ctxs, base87);
}
