//! Portable deterministic PRNGs obeying the Cymbalium CY6 numerical contract.
//!
//! - `SplitMix64`: exact 64-bit wrapping integer arithmetic for stateless event-keyed
//!   draws (Mechanism B) and 256-bit seed expansion.
//! - `Xoshiro256PlusPlus`: fast, high-quality 256-bit state generator for continuous
//!   noise excitation, Ornstein–Uhlenbeck modal drift, Givens diffusion, and direct shimmer.
//! - Domain separation ensures independent sub-streams (`instrument_seed`, `performance_seed`,
//!   `noise_seed`) never interfere regardless of which stochastic mechanisms are enabled.

use std::f64::consts::PI;

/// Domain tag for Ornstein–Uhlenbeck modal drift (`instrument_seed`).
pub const DOMAIN_INSTRUMENT_DRIFT: u64 = 0x1010_2020_3030_4040;
/// Domain tag for Mechanism A spatial noise excitation (`noise_seed`).
pub const DOMAIN_NOISE_EXCITATION: u64 = 0x2020_3030_4040_5050;
/// Domain tag for Mechanism D Givens mode diffusion (`noise_seed`).
pub const DOMAIN_GIVENS_DIFFUSION: u64 = 0x3030_4040_5050_6060;
/// Domain tag for Mechanism E direct metallic shimmer (`noise_seed`).
pub const DOMAIN_DIRECT_SHIMMER: u64 = 0x4040_5050_6060_7070;
/// Domain tag for Hi-Hat improved Pedal Chick progressive exciter (`chick_seed`).
pub const DOMAIN_HIHAT_CHICK: u64 = 0x5050_6060_7070_8080;
/// Domain tag for Hi-Hat Open Shimmer diffusion & HF shimmer (`chick_seed`).
pub const DOMAIN_HIHAT_OPEN_SHIM: u64 = 0x6060_7070_8080_9090;
/// Domain tag for Brush multi-point friction noise (`brush.seed`).
pub const DOMAIN_BRUSH_FRICTION: u64 = 0x7070_8080_9090_A0A0;
/// Domain tag for Brush direct metallic scrape noise (`brush.seed`).
pub const DOMAIN_BRUSH_SCRAPE: u64 = 0x8080_9090_A0A0_B0B0;
/// Domain tag for Brush modal drift (`brush.seed`).
pub const DOMAIN_BRUSH_DRIFT: u64 = 0x9090_A0A0_B0B0_C0C0;
/// Domain tag for Sizzle continuous noise bed (`sizzle.seed`).
pub const DOMAIN_SIZZLE_NOISE: u64 = 0xA0A0_B0B0_C0C0_D0D0;
/// Domain tag for Sizzle metallic micro-collision carrier (`sizzle.seed`).
pub const DOMAIN_SIZZLE_PING: u64 = 0xB0B0_C0C0_D0D0_E0E0;

const INV_2_POW_53: f64 = 1.0 / ((1u64 << 53) as f64);

/// Pure functional SplitMix64 step returning `(next_state, mixed_u64)`.
///
/// Exact bit-for-bit match with Python `cymbal_lab.stochastic._splitmix64_next`.
#[inline]
pub fn splitmix64_step(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (s, z)
}

/// Convert a 64-bit unsigned integer to IEEE-754 `f64` uniform in `[0, 1)` using the top 53 bits.
#[inline]
pub fn u64_to_unit_f64(z: u64) -> f64 {
    ((z >> 11) as f64) * INV_2_POW_53
}

/// Stateless, event-index-keyed uniform draw in `[-1.0, 1.0)`.
///
/// Exact bit-for-bit match with Python `cymbal_lab.stochastic._event_uniform`.
#[inline]
pub fn event_uniform_signed(seed: u64, event_index: u64, param_tag: u64) -> f64 {
    let key = (seed & 0xFFFF_FFFF)
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(event_index.wrapping_mul(0x85EB_CA77))
        .wrapping_add(param_tag.wrapping_mul(0xC2B2_AE3D));
    let (_, z) = splitmix64_step(key);
    2.0 * u64_to_unit_f64(z) - 1.0
}

/// Stateful SplitMix64 generator (used for seed expansion and reference tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let (s, z) = splitmix64_step(self.state);
        self.state = s;
        z
    }

    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        u64_to_unit_f64(self.next_u64())
    }
}

/// Portable Xoshiro256++ continuous PRNG seeded via SplitMix64 + fixed domain tag.
///
/// Paired Box–Muller Gaussian conversion uses a fixed floor `u1.max(1e-30)` and
/// consumes pairs in deterministic order (`cos` then `sin`), independent of host block sizes.
#[derive(Debug, Clone, PartialEq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Construct from a 64-bit seed and explicit stream domain tag.
    pub fn from_seed_and_domain(seed: u64, domain_tag: u64) -> Self {
        let init = seed ^ domain_tag.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut sm = SplitMix64::new(init);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 1;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Construct directly from a 64-bit seed (domain tag = 0, used for standard reference vectors).
    pub fn from_seed(seed: u64) -> Self {
        Self::from_seed_and_domain(seed, 0)
    }

    /// Generate the next 64-bit unsigned integer via Xoshiro256++ (Blackman & Vigna 2018).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform `f64` in `[0, 1)`.
    #[inline]
    pub fn next_f64_unit(&mut self) -> f64 {
        u64_to_unit_f64(self.next_u64())
    }

    /// Standard normal `N(0, 1)` via deterministic paired Box–Muller transform.
    #[inline]
    pub fn next_normal_f64(&mut self) -> f64 {
        if let Some(z1) = self.spare_normal.take() {
            return z1;
        }
        let u1 = self.next_f64_unit().max(1e-30);
        let u2 = self.next_f64_unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.spare_normal = Some(z1);
        z0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_known_reference_vectors() {
        let mut sm = SplitMix64::new(0);
        assert_eq!(sm.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(sm.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(sm.next_u64(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn xoshiro256pp_is_deterministic_and_domain_separated() {
        let mut a = Xoshiro256PlusPlus::from_seed_and_domain(303, DOMAIN_NOISE_EXCITATION);
        let mut b = Xoshiro256PlusPlus::from_seed_and_domain(303, DOMAIN_NOISE_EXCITATION);
        let mut c = Xoshiro256PlusPlus::from_seed_and_domain(303, DOMAIN_GIVENS_DIFFUSION);
        for _ in 0..32 {
            let va = a.next_u64();
            let vb = b.next_u64();
            let vc = c.next_u64();
            assert_eq!(va, vb);
            assert_ne!(va, vc);
        }
    }

    #[test]
    fn box_muller_normal_has_expected_mean_and_variance() {
        let mut rng = Xoshiro256PlusPlus::from_seed(42);
        let n = 40_000;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..n {
            let x = rng.next_normal_f64();
            assert!(x.is_finite());
            sum += x;
            sum_sq += x * x;
        }
        let mean = sum / (n as f64);
        let var = sum_sq / (n as f64) - mean * mean;
        assert!(mean.abs() < 0.02, "mean={mean}");
        assert!((var - 1.0).abs() < 0.03, "var={var}");
    }

    #[test]
    fn event_uniform_signed_bounds_and_determinism() {
        for idx in 0..50 {
            for tag in 1..=5 {
                let u = event_uniform_signed(202, idx, tag);
                assert!((-1.0..1.0).contains(&u));
                assert_eq!(u, event_uniform_signed(202, idx, tag));
            }
        }
    }
}
