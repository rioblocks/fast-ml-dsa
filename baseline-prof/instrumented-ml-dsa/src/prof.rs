//! Lightweight RDTSC phase-attribution profiler for `ml-dsa` v0.1.3 baseline analysis.

use core::cell::RefCell;

#[inline(always)]
pub fn rdtsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: x86_64 always supports RDTSC.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProfileState {
    // KeyGen
    pub kg_calls: u64,
    pub kg_total: u64,
    pub kg_seed_hash: u64,
    pub kg_expand_a: u64,
    pub kg_expand_s: u64,
    pub kg_s1_ntt: u64,
    pub kg_mat_vec: u64,
    pub kg_inv_ntt_add: u64,
    pub kg_power2round: u64,
    pub kg_pk_encode_tr: u64,
    pub kg_vk_precompute: u64,
    pub kg_sk_precompute: u64,

    // Sign
    pub sign_calls: u64,
    pub sign_total: u64,
    pub sign_attempts: u64,
    pub sign_attempts_min: u64,
    pub sign_attempts_max: u64,
    pub sign_reject_z: u64,
    pub sign_reject_r0: u64,
    pub sign_reject_ct0: u64,
    pub sign_reject_hint: u64,

    pub sign_mu_and_rhopp: u64,
    pub sign_expand_mask_xof: u64,
    pub sign_expand_mask_unpack: u64,
    pub sign_y_ntt: u64,
    pub sign_ay_mat_vec: u64,
    pub sign_w_inv_ntt: u64,
    pub sign_w_high_bits: u64,
    pub sign_encode_w1_c_tilde: u64,
    pub sign_sample_in_ball_ntt: u64,
    pub sign_cs1_z: u64,
    pub sign_cs2_r0: u64,
    pub sign_norm_check_1: u64,
    pub sign_ct0_hint: u64,
    pub sign_norm_check_2: u64,
    pub sign_final_z: u64,

    // Verify
    pub ver_calls: u64,
    pub ver_total: u64,
    pub ver_mu: u64,
    pub ver_sample_in_ball: u64,
    pub ver_z_c_ntt: u64,
    pub ver_az_mat_vec: u64,
    pub ver_ct1_sub_invntt: u64,
    pub ver_use_hint: u64,
    pub ver_encode_w1_hash: u64,

    // VK decode
    pub vk_dec_calls: u64,
    pub vk_dec_total: u64,
    pub vk_dec_t1: u64,
    pub vk_dec_expand_a: u64,
    pub vk_dec_t1_2d_ntt: u64,
    pub vk_dec_tr: u64,

    // Sig encode
    pub sig_enc_calls: u64,
    pub sig_enc_total: u64,
    pub sig_enc_z: u64,
    pub sig_enc_hint: u64,
    pub sig_enc_concat: u64,

    // Sig decode
    pub sig_dec_calls: u64,
    pub sig_dec_total: u64,
    pub sig_dec_z: u64,
    pub sig_dec_hint: u64,
    pub sig_dec_norm: u64,

    // Control flag so VK::new inside KeyGen vs VK::decode can be attributed cleanly
    pub in_vk_decode: bool,
    pub enabled: bool,
}

impl ProfileState {
    pub fn reset(&mut self) {
        *self = Self {
            sign_attempts_min: u64::MAX,
            enabled: true,
            ..Self::default()
        };
    }
}

thread_local! {
    static STATE: RefCell<ProfileState> = RefCell::new(ProfileState {
        sign_attempts_min: u64::MAX,
        enabled: false,
        ..ProfileState::default()
    });
}

#[inline(always)]
pub fn reset() {
    STATE.with(|s| s.borrow_mut().reset());
}

#[inline(always)]
pub fn snapshot() -> ProfileState {
    STATE.with(|s| *s.borrow())
}

#[inline(always)]
pub fn is_enabled() -> bool {
    STATE.with(|s| s.borrow().enabled)
}

#[inline(always)]
pub fn with_state(f: impl FnOnce(&mut ProfileState)) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if st.enabled {
            f(&mut st);
        }
    });
}

#[inline(always)]
pub fn set_enabled(enabled: bool) {
    STATE.with(|s| s.borrow_mut().enabled = enabled);
}
