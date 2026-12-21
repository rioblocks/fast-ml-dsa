use ml_dsa::{
    ExpandedSigningKey, Keypair, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Seed, Signature,
    SigningKey, VerifyingKey,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_live_add(n: usize) {
    let cur = LIVE_BYTES.fetch_add(n, Ordering::Relaxed) + n;
    let mut peak = PEAK_LIVE_BYTES.load(Ordering::Relaxed);
    while cur > peak {
        match PEAK_LIVE_BYTES.compare_exchange_weak(peak, cur, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => break,
            Err(p) => peak = p,
        }
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            record_live_add(layout.size());
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACKING.load(Ordering::Relaxed) {
            DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            if new_size > layout.size() {
                record_live_add(new_size - layout.size());
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Clone, Copy)]
struct AllocSnap {
    allocs: usize,
    reallocs: usize,
    deallocs: usize,
    bytes: usize,
    peak_live: usize,
}

fn measure_alloc(n: usize, mut f: impl FnMut(usize)) -> AllocSnap {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    DEALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    LIVE_BYTES.store(0, Ordering::SeqCst);
    PEAK_LIVE_BYTES.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    for i in 0..n {
        f(i);
    }
    TRACKING.store(false, Ordering::SeqCst);
    AllocSnap {
        allocs: ALLOC_COUNT.load(Ordering::SeqCst),
        reallocs: REALLOC_COUNT.load(Ordering::SeqCst),
        deallocs: DEALLOC_COUNT.load(Ordering::SeqCst),
        bytes: ALLOC_BYTES.load(Ordering::SeqCst),
        peak_live: PEAK_LIVE_BYTES.load(Ordering::SeqCst),
    }
}

fn print_alloc(label: &str, s: AllocSnap, n: usize) {
    println!(
        "  {:<30} allocs {:>6.2} | reallocs {:>5.2} | bytes {:>9.0} | peak_live {:>8}",
        label,
        s.allocs as f64 / n as f64,
        s.reallocs as f64 / n as f64,
        s.bytes as f64 / n as f64,
        s.peak_live,
    );
}

fn make_seed(i: usize) -> Seed {
    let mut out = [0u8; 32];
    let mut x = (i as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    for chunk in out.chunks_exact_mut(8) {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        chunk.copy_from_slice(&x.to_le_bytes());
    }
    Seed::from(out)
}

#[allow(deprecated)]
fn profile_param<P: MlDsaParams>(name: &str) {
    println!("\n=== Heap Allocation Profile — {} ===", name);
    const N: usize = 64;
    let seeds: Vec<Seed> = (0..N).map(make_seed).collect();
    let msgs: Vec<[u8; 64]> = (0..N).map(|i| [i as u8; 64]).collect();
    let ctx = [0x22u8; 16];

    let sks: Vec<SigningKey<P>> = seeds.iter().map(SigningKey::<P>::from_seed).collect();
    let sk_bytes: Vec<_> = sks.iter().map(|sk| sk.expanded_key().to_expanded()).collect();
    let vks: Vec<VerifyingKey<P>> = sks.iter().map(|sk| sk.verifying_key()).collect();
    let vk_bytes: Vec<_> = vks.iter().map(|vk| vk.encode()).collect();
    let sigs: Vec<Signature<P>> = (0..N)
        .map(|i| {
            sks[i]
                .expanded_key()
                .sign_deterministic(&msgs[i], &ctx)
                .unwrap()
        })
        .collect();
    let sig_bytes: Vec<_> = sigs.iter().map(|sig| sig.encode()).collect();

    print_alloc(
        "SigningKey::from_seed",
        measure_alloc(N, |i| {
            black_box(SigningKey::<P>::from_seed(&seeds[i]));
        }),
        N,
    );
    print_alloc(
        "ExpandedSigningKey::from_exp",
        measure_alloc(N, |i| {
            black_box(ExpandedSigningKey::<P>::from_expanded(&sk_bytes[i]));
        }),
        N,
    );
    print_alloc(
        "ExpandedSigningKey::to_exp",
        measure_alloc(N, |i| {
            black_box(sks[i].expanded_key().to_expanded());
        }),
        N,
    );
    print_alloc(
        "sign_deterministic (64-avg)",
        measure_alloc(N, |i| {
            black_box(
                sks[i]
                    .expanded_key()
                    .sign_deterministic(&msgs[i], &ctx)
                    .unwrap(),
            );
        }),
        N,
    );
    print_alloc(
        "Signature::encode",
        measure_alloc(N, |i| {
            black_box(sigs[i].encode());
        }),
        N,
    );
    print_alloc(
        "Signature::decode",
        measure_alloc(N, |i| {
            black_box(Signature::<P>::decode(&sig_bytes[i]).unwrap());
        }),
        N,
    );
    print_alloc(
        "VerifyingKey::encode",
        measure_alloc(N, |i| {
            black_box(vks[i].encode());
        }),
        N,
    );
    print_alloc(
        "VerifyingKey::decode",
        measure_alloc(N, |i| {
            black_box(VerifyingKey::<P>::decode(&vk_bytes[i]));
        }),
        N,
    );
    print_alloc(
        "verify_with_context",
        measure_alloc(N, |i| {
            black_box(vks[i].verify_with_context(&msgs[i], &ctx, &sigs[i]));
        }),
        N,
    );
}

fn main() {
    profile_param::<MlDsa44>("MlDsa44");
    profile_param::<MlDsa65>("MlDsa65");
    profile_param::<MlDsa87>("MlDsa87");
}
