//! Verifies that every core `fast-ml-dsa` operation performs EXACTLY 0 heap allocations.

use fast_ml_dsa::{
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

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn assert_zero_alloc(name: &str, f: impl FnOnce()) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let reallocs = REALLOC_COUNT.load(Ordering::SeqCst);
    println!("  {:<32} allocs={} reallocs={}", name, allocs, reallocs);
    assert_eq!(allocs, 0, "{name} performed {allocs} heap allocations!");
    assert_eq!(reallocs, 0, "{name} performed {reallocs} heap reallocations!");
}

#[allow(deprecated)]
fn check_param<P: MlDsaParams>(label: &str) {
    println!("\n=== Zero-Allocation Check: {} ===", label);
    let seed = Seed::from([0x5A; 32]);
    let msg = b"zero allocation verification message";
    let ctx = b"ctx";

    let sk = SigningKey::<P>::from_seed(&seed);
    let sk_bytes = sk.expanded_key().to_expanded();
    let vk = sk.verifying_key();
    let vk_bytes = vk.encode();
    let sig = sk.expanded_key().sign_deterministic(msg, ctx).unwrap();
    let sig_bytes = sig.encode();

    assert_zero_alloc("SigningKey::from_seed", || {
        black_box(SigningKey::<P>::from_seed(&seed));
    });
    assert_zero_alloc("SigningKey::generate_keypair_enc", || {
        black_box(SigningKey::<P>::generate_keypair_encoded(&seed));
    });
    assert_zero_alloc("ExpandedSigningKey::from_exp", || {
        black_box(ExpandedSigningKey::<P>::from_expanded(&sk_bytes));
    });
    assert_zero_alloc("ExpandedSigningKey::to_exp", || {
        black_box(sk.expanded_key().to_expanded());
    });
    assert_zero_alloc("sign_deterministic", || {
        black_box(sk.expanded_key().sign_deterministic(msg, ctx).unwrap());
    });
    assert_zero_alloc("Signature::encode", || {
        black_box(sig.encode());
    });
    assert_zero_alloc("Signature::decode", || {
        black_box(Signature::<P>::decode(&sig_bytes).unwrap());
    });
    assert_zero_alloc("VerifyingKey::encode", || {
        black_box(vk.encode());
    });
    assert_zero_alloc("VerifyingKey::decode", || {
        black_box(VerifyingKey::<P>::decode(&vk_bytes));
    });
    assert_zero_alloc("verify_with_context", || {
        black_box(vk.verify_with_context(msg, ctx, &sig));
    });
    assert_zero_alloc("verify_encoded (streaming)", || {
        black_box(VerifyingKey::<P>::verify_encoded(&vk_bytes, msg, ctx, &sig_bytes));
    });
}

fn main() {
    check_param::<MlDsa44>("ML-DSA-44");
    check_param::<MlDsa65>("ML-DSA-65");
    check_param::<MlDsa87>("ML-DSA-87");
    println!("\n[OK] All core operations verified at EXACTLY 0 heap allocations!");
}
