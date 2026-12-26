//! Rivet and Chain Sizzle Cymbal Add-on (Noise Sizzle + Stochastic Micro-Collisions + Hybrid).
//!
//! Faithfully ports `cymbal_lab.sizzle` as an orthogonal, opt-in processor composable with
//! any cymbal preset and any exciter (Stick, Mallet, Brush, External Audio):
//! - When `enabled == false` or `sizzle_amount <= 1e-6`: zero overhead, bit-exact bypass.
//! - Passive damping loading (`sizzle_damping`) acts as an energy sink on cymbal modes.
//! - Strictly bounded modal re-excitation (`re_excitation_ratio <= 0.25`) guarantees
//!   dissipative net energy balance (impossible to self-sustain!).
//! - Fixed internal control quantum (`Q_ctrl = 48` samples) + circular burst ring buffer
//!   (`1024` samples) guarantees strict block-size invariance and exact silence at rest/Choke.

use std::f64::consts::PI;

use crate::error::{CymbaliumError, Result};
use crate::filter::{butter_bandpass_sos, SosFilter};
use crate::json::JsonValue;
use crate::mode_bank::ModeBank;
use crate::prng::{
    event_uniform_signed, Xoshiro256PlusPlus, DOMAIN_SIZZLE_NOISE, DOMAIN_SIZZLE_PING,
};

#[inline]
fn u01(seed: u64, key_idx: u64, tag: u64) -> f64 {
    0.5 * (event_uniform_signed(seed, key_idx, tag) + 1.0)
}

/// Physical sizzle attachment type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizzleType {
    /// Discrete metal rivets in drilled holes near outer bow/edge (`r ~ 0.83..0.88`).
    Rivet,
    /// Draped metal bead chain from inner bow (`r = 0.38`) to edge (`r = 0.91`).
    Chain,
}

impl SizzleType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "rivet" | "rivets" => Ok(Self::Rivet),
            "chain" => Ok(Self::Chain),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown sizzle_type '{other}' (expected 'rivet' or 'chain')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rivet => "rivet",
            Self::Chain => "chain",
        }
    }
}

/// Synthesis mechanism for Sizzle sound generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizzleMode {
    /// Continuous vibration-gated band-limited noise sizzle only.
    Noise,
    /// Discrete stochastic micro-collision bursts + bounded modal re-excitation only.
    Stochastic,
    /// Hybrid combination of both (recommended CY5.5 default).
    Hybrid,
}

impl SizzleMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "noise" => Ok(Self::Noise),
            "stochastic" => Ok(Self::Stochastic),
            "hybrid" => Ok(Self::Hybrid),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown sizzle_mode '{other}' (expected 'noise', 'stochastic', or 'hybrid')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Noise => "noise",
            Self::Stochastic => "stochastic",
            Self::Hybrid => "hybrid",
        }
    }
}

/// Configuration for Rivet / Chain Sizzle add-on.
#[derive(Debug, Clone, PartialEq)]
pub struct SizzleConfig {
    pub enabled: bool,
    pub sizzle_amount: f64,
    pub sizzle_type: SizzleType,
    pub sizzle_mode: SizzleMode,
    pub contact_count: usize,
    pub contact_spread: f64,
    pub collision_density: f64,
    pub metallic_character: f64,
    pub sizzle_damping: f64,
    pub re_excitation_ratio: f64,
    pub seed: u64,
}

impl Default for SizzleConfig {
    fn default() -> Self {
        Self::off()
    }
}

impl SizzleConfig {
    pub fn off() -> Self {
        Self {
            enabled: false,
            sizzle_amount: 0.0,
            sizzle_type: SizzleType::Rivet,
            sizzle_mode: SizzleMode::Hybrid,
            contact_count: 4,
            contact_spread: 0.32,
            collision_density: 0.65,
            metallic_character: 0.68,
            sizzle_damping: 0.22,
            re_excitation_ratio: 0.10,
            seed: 5580,
        }
    }

    /// CY5.5 Supplement S03 Rivet Mild preset (3 rivets, rated "良い").
    pub fn rivet_mild(seed: u64) -> Self {
        Self {
            enabled: true,
            sizzle_amount: 0.40,
            sizzle_type: SizzleType::Rivet,
            sizzle_mode: SizzleMode::Hybrid,
            contact_count: 3,
            contact_spread: 0.25,
            collision_density: 0.52,
            metallic_character: 0.65,
            sizzle_damping: 0.14,
            re_excitation_ratio: 0.10,
            seed,
        }
    }

    /// CY5.5 Supplement S04 Rivet Medium preset (4 rivets, rated "良い").
    pub fn rivet_medium(seed: u64) -> Self {
        Self {
            enabled: true,
            sizzle_amount: 0.72,
            sizzle_type: SizzleType::Rivet,
            sizzle_mode: SizzleMode::Hybrid,
            contact_count: 4,
            contact_spread: 0.34,
            collision_density: 0.72,
            metallic_character: 0.72,
            sizzle_damping: 0.22,
            re_excitation_ratio: 0.10,
            seed,
        }
    }

    /// CY5.5 Supplement S05 Chain Sizzle preset (14-bead draped chain, rated "良い").
    pub fn chain(seed: u64) -> Self {
        Self {
            enabled: true,
            sizzle_amount: 0.68,
            sizzle_type: SizzleType::Chain,
            sizzle_mode: SizzleMode::Hybrid,
            contact_count: 14,
            contact_spread: 0.18,
            collision_density: 0.82,
            metallic_character: 0.55,
            sizzle_damping: 0.38,
            re_excitation_ratio: 0.10,
            seed,
        }
    }

    pub fn from_preset_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::off()),
            "rivet_mild" | "rivet-mild" | "rivet_weak" => Ok(Self::rivet_mild(5580)),
            "rivet" | "rivet_medium" | "rivet-medium" | "rivet_med" => Ok(Self::rivet_medium(5582)),
            "chain" => Ok(Self::chain(5584)),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown sizzle preset '{other}' (expected off, rivet_mild, rivet_medium, chain)"
            ))),
        }
    }

    pub fn is_active(&self) -> bool {
        self.enabled && self.sizzle_amount > 1e-6
    }

    pub fn validate(&self) -> Result<()> {
        let chk = |n: &str, v: f64, lo: f64, hi: f64| -> Result<()> {
            if !v.is_finite() || !(lo..=hi).contains(&v) {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "sizzle.{n} must be in [{lo}, {hi}], got {v}"
                )));
            }
            Ok(())
        };
        chk("sizzle_amount", self.sizzle_amount, 0.0, 1.5)?;
        chk("contact_spread", self.contact_spread, 0.05, 1.0)?;
        chk("collision_density", self.collision_density, 0.05, 1.5)?;
        chk("metallic_character", self.metallic_character, 0.0, 1.0)?;
        chk("sizzle_damping", self.sizzle_damping, 0.0, 1.0)?;
        chk("re_excitation_ratio", self.re_excitation_ratio, 0.0, 0.25)?;
        if !(1..=20).contains(&self.contact_count) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "sizzle.contact_count must be in 1..=20, got {}",
                self.contact_count
            )));
        }
        Ok(())
    }

    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        if obj.as_object().is_none() {
            return Err(CymbaliumError::Json(
                "sizzle config must be a JSON object".into(),
            ));
        }
        let mut c = match obj.opt_str("preset")? {
            Some(name) => Self::from_preset_name(name)?,
            None => Self::off(),
        };
        if let Some(v) = obj.opt_bool("enabled")? {
            c.enabled = v;
        }
        if let Some(v) = obj.opt_f64("sizzle_amount")? {
            c.sizzle_amount = v;
        }
        if let Some(s) = obj.opt_str("sizzle_type")? {
            c.sizzle_type = SizzleType::parse(s)?;
        }
        if let Some(s) = obj.opt_str("sizzle_mode")? {
            c.sizzle_mode = SizzleMode::parse(s)?;
        }
        if let Some(v) = obj.opt_u64("contact_count")? {
            c.contact_count = v as usize;
        }
        if let Some(v) = obj.opt_f64("contact_spread")? {
            c.contact_spread = v;
        }
        if let Some(v) = obj.opt_f64("collision_density")? {
            c.collision_density = v;
        }
        if let Some(v) = obj.opt_f64("metallic_character")? {
            c.metallic_character = v;
        }
        if let Some(v) = obj.opt_f64("sizzle_damping")? {
            c.sizzle_damping = v;
        }
        if let Some(v) = obj.opt_f64("re_excitation_ratio")? {
            c.re_excitation_ratio = v;
        }
        if let Some(v) = obj.opt_u64("seed")? {
            c.seed = v;
        }
        c.validate()?;
        Ok(c)
    }
}

/// Runtime diagnostics from `SizzleProcessor`.
#[derive(Debug, Clone, Default)]
pub struct SizzleDiagnostics {
    pub enabled: bool,
    pub sizzle_type: String,
    pub sizzle_mode: String,
    pub sizzle_amount: f64,
    pub contact_count: usize,
    pub passive_damping_1_s: f64,
    pub total_collisions: usize,
    pub re_excite_energy: f64,
    pub sizzle_direct_rms_ratio: f64,
    pub seed: u64,
}

/// Streaming fixed-quantum (`Q_ctrl = 48`) passive Sizzle processor.
#[derive(Debug, Clone)]
pub(crate) struct SizzleProcessor {
    cfg: SizzleConfig,
    sr: u32,
    dt: f64,
    mode_count: usize,
    active: bool,
    amt: f64,
    extra_damp_1_s: f64,
    passive_damp_mult_sample: f64,

    k_pts: usize,
    phi_sense: Vec<Vec<f64>>, // K x M_active (unit-norm sensing rows)
    phi_drive: Vec<Vec<f64>>, // K x M_active (spatial * excitation_gains)
    s_over_wd: Vec<f64>,
    loc_env: Vec<f64>,

    quantum_len: usize,
    quantum_idx: u64,
    sample_in_quantum: usize,

    // Cached quantum outputs
    cached_noise_gain: f64,
    cached_re_force: Vec<f64>,
    has_cached_re_force: bool,

    // Circular ring buffer (size 2048) for decaying micro-collision burst envelopes
    burst_ring: Vec<f64>,
    ring_cursor: usize,

    // Streaming deterministic filters & PRNGs
    rng_noise: Xoshiro256PlusPlus,
    rng_ping: Xoshiro256PlusPlus,
    sos_noise: SosFilter,
    sos_noise_scale: f64,
    sos_ping: SosFilter,
    sos_ping_scale: f64,

    // Diagnostics
    total_collisions: usize,
    re_excite_energy: f64,
    sizzle_rms_sq_sum: f64,
    modal_rms_sq_sum: f64,
    total_samples: u64,
}

impl SizzleProcessor {
    const RING_LEN: usize = 2048;

    pub(crate) fn new(
        cfg: SizzleConfig,
        bank: &ModeBank,
        active_indices: &[usize],
        sample_rate: u32,
        quantum_len: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        let sr_f = sample_rate as f64;
        let dt = 1.0 / sr_f;
        let m = active_indices.len();
        let amt = if cfg.enabled {
            cfg.sizzle_amount.clamp(0.0, 1.5)
        } else {
            0.0
        };
        let active = amt > 1e-6;

        let base_damp = if cfg.sizzle_type == SizzleType::Chain {
            0.45
        } else {
            0.18
        };
        let extra_damp_1_s = base_damp * cfg.sizzle_damping.clamp(0.0, 1.0) * amt.min(1.0);
        let passive_damp_mult_sample = if active {
            (-extra_damp_1_s * dt).exp()
        } else {
            1.0
        };

        let k_pts = cfg.contact_count.clamp(1, 20);
        let mut phi_sense = Vec::with_capacity(k_pts);
        let mut phi_drive = Vec::with_capacity(k_pts);
        for j in 0..k_pts {
            let u = (j as f64) / ((k_pts.saturating_sub(1)).max(1) as f64);
            let (rj_raw, thj) = if cfg.sizzle_type == SizzleType::Chain {
                let rj = 0.38 + 0.53 * u + 0.015 * (u01(cfg.seed, j as u64, 1) - 0.5);
                let th = 0.40 + cfg.contact_spread * 2.0 * PI * (0.25 * (PI * u).sin() + 0.15 * u);
                (rj, th)
            } else {
                let rj = 0.84 + 0.04 * (u01(cfg.seed, j as u64, 1) - 0.5);
                let span_rad = (cfg.contact_spread.clamp(0.05, 1.0) * 2.0 * PI).max(0.25);
                let th = 0.35 + span_rad * u + 0.06 * (u01(cfg.seed, j as u64, 2) - 0.5);
                (rj, th)
            };
            let rj = rj_raw.clamp(0.25, 0.96);
            let full = bank.spatial_response(rj, thj);
            let mut row = Vec::with_capacity(m);
            let mut drv = Vec::with_capacity(m);
            let mut norm_sq = 0.0_f64;
            for &orig_k in active_indices {
                let v = full[orig_k];
                row.push(v);
                drv.push(v * bank.excitation_gains[orig_k]);
                norm_sq += v * v;
            }
            let inv_norm = 1.0 / norm_sq.sqrt().max(1e-6);
            for v in &mut row {
                *v *= inv_norm;
            }
            phi_sense.push(row);
            phi_drive.push(drv);
        }

        let mut s_over_wd = Vec::with_capacity(m);
        for &orig_k in active_indices {
            let w0 = 2.0 * PI * bank.frequencies_hz[orig_k];
            let s0 = bank.decay_rates[orig_k];
            let wd = (w0 * w0 - s0 * s0).max(1e-6).sqrt();
            s_over_wd.push(s0 / wd);
        }

        let nyq = 0.5 * sr_f;
        let mc = cfg.metallic_character.clamp(0.0, 1.0);
        let (f_lo_n, f_hi_n, f_lo_p, f_hi_p) = if cfg.sizzle_type == SizzleType::Chain {
            (
                3200.0 + 1200.0 * mc,
                (13_500.0 + 2800.0 * mc).min(nyq * 0.92),
                4200.0 + 1600.0 * mc,
                (14_800.0 + 2500.0 * mc).min(nyq * 0.92),
            )
        } else {
            (
                4800.0 + 1600.0 * mc,
                (15_500.0 + 2200.0 * mc).min(nyq * 0.92),
                5800.0 + 2200.0 * mc,
                (16_800.0 + 1800.0 * mc).min(nyq * 0.92),
            )
        };
        let sos_noise = butter_bandpass_sos(3, f_lo_n, f_hi_n, sr_f)?;
        let sos_noise_scale = 1.0 / sos_noise.white_noise_rms_gain(4096);
        let sos_ping = butter_bandpass_sos(3, f_lo_p, f_hi_p, sr_f)?;
        let sos_ping_scale = 1.0 / sos_ping.white_noise_rms_gain(4096);

        let seed = cfg.seed;
        Ok(Self {
            cfg,
            sr: sample_rate,
            dt,
            mode_count: m,
            active,
            amt,
            extra_damp_1_s,
            passive_damp_mult_sample,
            k_pts,
            phi_sense,
            phi_drive,
            s_over_wd,
            loc_env: vec![0.0; k_pts],
            quantum_len: quantum_len.max(16),
            quantum_idx: 0,
            sample_in_quantum: 0,
            cached_noise_gain: 0.0,
            cached_re_force: vec![0.0; m],
            has_cached_re_force: false,
            burst_ring: vec![0.0; Self::RING_LEN],
            ring_cursor: 0,
            rng_noise: Xoshiro256PlusPlus::from_seed_and_domain(seed, DOMAIN_SIZZLE_NOISE),
            rng_ping: Xoshiro256PlusPlus::from_seed_and_domain(seed, DOMAIN_SIZZLE_PING),
            sos_noise,
            sos_noise_scale,
            sos_ping,
            sos_ping_scale,
            total_collisions: 0,
            re_excite_energy: 0.0,
            sizzle_rms_sq_sum: 0.0,
            modal_rms_sq_sum: 0.0,
            total_samples: 0,
        })
    }

    #[inline]
    pub(crate) fn passive_damp_mult_sample(&self) -> f64 {
        self.passive_damp_mult_sample
    }

    pub(crate) fn reset(&mut self) {
        self.loc_env.fill(0.0);
        self.quantum_idx = 0;
        self.sample_in_quantum = 0;
        self.cached_noise_gain = 0.0;
        self.cached_re_force.fill(0.0);
        self.has_cached_re_force = false;
        self.burst_ring.fill(0.0);
        self.ring_cursor = 0;
        self.rng_noise =
            Xoshiro256PlusPlus::from_seed_and_domain(self.cfg.seed, DOMAIN_SIZZLE_NOISE);
        self.rng_ping = Xoshiro256PlusPlus::from_seed_and_domain(self.cfg.seed, DOMAIN_SIZZLE_PING);
        self.sos_noise.reset();
        self.sos_ping.reset();
        self.total_collisions = 0;
        self.re_excite_energy = 0.0;
        self.sizzle_rms_sq_sum = 0.0;
        self.modal_rms_sq_sum = 0.0;
        self.total_samples = 0;
    }

    /// Update fixed-quantum sizzle sensing & stochastic micro-collision generation,
    /// apply bounded modal re-excitation, and return unscaled direct metallic sizzle sample.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_sample(
        &mut self,
        choked: bool,
        z_re: &mut [f64],
        z_im: &mut [f64],
        b_re: &[f64],
        b_im: &[f64],
    ) -> f64 {
        if !self.active {
            return 0.0;
        }

        // 1. Fixed internal quantum update (Q_ctrl samples -> block-size invariant!)
        if self.sample_in_quantum == 0 {
            self.update_quantum(choked, z_re, z_im);
        }

        // 2. Always advance deterministic carrier filters
        let n_sample =
            self.sos_noise.process(self.rng_noise.next_normal_f64()) * self.sos_noise_scale;
        let p_sample = self.sos_ping.process(self.rng_ping.next_normal_f64()) * self.sos_ping_scale;

        // Read and clear current ring slot
        let burst_env = self.burst_ring[self.ring_cursor];
        self.burst_ring[self.ring_cursor] = 0.0;
        self.ring_cursor = (self.ring_cursor + 1) % Self::RING_LEN;

        let direct = if choked {
            0.0
        } else {
            // Apply bounded passive modal re-excitation
            if self.has_cached_re_force {
                let m = self.mode_count;
                for k in 0..m {
                    let fk = self.cached_re_force[k];
                    if fk != 0.0 {
                        z_re[k] += b_re[k] * fk;
                        z_im[k] += b_im[k] * fk;
                    }
                }
            }
            self.cached_noise_gain * n_sample + burst_env * p_sample
        };

        self.sample_in_quantum += 1;
        if self.sample_in_quantum >= self.quantum_len {
            self.sample_in_quantum = 0;
            self.quantum_idx += 1;
        }

        direct
    }

    fn update_quantum(&mut self, choked: bool, z_re: &[f64], z_im: &[f64]) {
        self.cached_noise_gain = 0.0;
        self.has_cached_re_force = false;
        self.cached_re_force.fill(0.0);

        if choked {
            for e in &mut self.loc_env {
                *e *= 0.2;
            }
            self.burst_ring.fill(0.0);
            return;
        }

        let m = self.mode_count;
        let mut z_norm_sq = 0.0_f64;
        for k in 0..m {
            z_norm_sq += z_re[k] * z_re[k] + z_im[k] * z_im[k];
        }
        if z_norm_sq <= 1e-13 {
            for e in &mut self.loc_env {
                *e *= 0.5;
            }
            return;
        }

        // Local velocity magnitude at each contact point
        let dt_blk = (self.quantum_len as f64) * self.dt;
        let alpha_env = (-dt_blk / 0.016).exp();
        let one_m = 1.0 - alpha_env;

        let v_thresh = if self.cfg.sizzle_type == SizzleType::Rivet {
            0.000018
        } else {
            0.000012
        };
        let v_rate_ref = 0.0008_f64;
        let v_amp_ref = 0.0038_f64;

        let mut act_j = [0.0_f64; 20];
        let mut amp_j = [0.0_f64; 20];
        let mut act_sum = 0.0_f64;
        let mut amp_sum = 0.0_f64;

        for j in 0..self.k_pts {
            let mut v_dot = 0.0_f64;
            for k in 0..m {
                let q_vel = z_re[k] + self.s_over_wd[k] * z_im[k];
                v_dot += self.phi_sense[j][k] * q_vel;
            }
            self.loc_env[j] = alpha_env * self.loc_env[j] + one_m * v_dot.abs();
            let exc = (self.loc_env[j] - v_thresh).max(0.0);
            let act = exc / (exc + v_rate_ref);
            let amp = (exc / v_amp_ref).min(1.35);
            act_j[j] = act;
            amp_j[j] = amp;
            act_sum += act;
            amp_sum += amp;
        }

        let inv_k = 1.0 / (self.k_pts as f64);
        let act_mean = act_sum * inv_k;
        let amp_mean = amp_sum * inv_k;
        if act_mean <= 1e-6 {
            return;
        }

        let use_noise = matches!(self.cfg.sizzle_mode, SizzleMode::Noise | SizzleMode::Hybrid);
        let use_stoch = matches!(
            self.cfg.sizzle_mode,
            SizzleMode::Stochastic | SizzleMode::Hybrid
        );

        if use_noise {
            let n_weight = (if self.cfg.sizzle_mode == SizzleMode::Noise {
                0.0055
            } else {
                0.0024
            }) * (if self.cfg.sizzle_type == SizzleType::Chain {
                1.25
            } else {
                0.95
            });
            self.cached_noise_gain = n_weight * self.amt * amp_mean;
        }

        if use_stoch {
            let dens = self.cfg.collision_density.clamp(0.05, 1.5);
            let rate_base = (if self.cfg.sizzle_type == SizzleType::Rivet {
                76.0
            } else {
                48.0
            }) * dens;
            let tau_burst = if self.cfg.sizzle_type == SizzleType::Rivet {
                0.0028
            } else {
                0.0045
            };
            let burst_len = ((4.5 * tau_burst * (self.sr as f64)).round_ties_even() as usize)
                .min(Self::RING_LEN - self.quantum_len);
            let norm_k = 1.0 / (self.k_pts as f64).sqrt();
            let re_bound = self.cfg.re_excitation_ratio.clamp(0.0, 0.25);

            let mut any_re = false;
            for j in 0..self.k_pts {
                let aj = act_j[j];
                let amj = amp_j[j];
                if aj <= 1e-5 || amj <= 1e-6 {
                    continue;
                }
                let p_hit = (rate_base * aj.powf(0.75) * dt_blk).min(0.85);
                let key = self.quantum_idx * (self.k_pts as u64) + (j as u64);
                let u_draw = u01(self.cfg.seed, key, 41);
                if u_draw < p_hit {
                    self.total_collisions += 1;
                    let u_pos = u01(self.cfg.seed, key, 42);
                    let u_amp = 0.45 + 1.10 * u01(self.cfg.seed, key, 43);
                    let offset =
                        ((u_pos * (self.quantum_len as f64)) as usize).min(self.quantum_len - 1);
                    let b_gain = (if self.cfg.sizzle_type == SizzleType::Rivet {
                        0.0115
                    } else {
                        0.0085
                    }) * self.amt
                        * amj
                        * u_amp
                        * norm_k;

                    for t_i in 0..burst_len {
                        let t_b = (t_i as f64) * self.dt;
                        let b_env =
                            b_gain * (1.0 - (-t_b / 0.00025).exp()) * (-t_b / tau_burst).exp();
                        let ring_idx = (self.ring_cursor + offset + t_i) % Self::RING_LEN;
                        self.burst_ring[ring_idx] += b_env;
                    }

                    if re_bound > 1e-5 {
                        let f_re = 0.018 * re_bound * self.amt * aj * u_amp * norm_k;
                        for k in 0..m {
                            self.cached_re_force[k] += f_re * self.phi_drive[j][k];
                        }
                        any_re = true;
                    }
                }
            }

            if any_re {
                self.has_cached_re_force = true;
                let mut e_sq = 0.0_f64;
                for &v in &self.cached_re_force {
                    e_sq += v * v;
                }
                self.re_excite_energy += e_sq * (self.quantum_len as f64);
            }
        }
    }

    pub(crate) fn record_output(&mut self, modal_scaled: f64, sizzle_scaled: f64) {
        self.modal_rms_sq_sum += modal_scaled * modal_scaled;
        self.sizzle_rms_sq_sum += sizzle_scaled * sizzle_scaled;
        self.total_samples += 1;
    }

    pub(crate) fn diagnostics(&self) -> SizzleDiagnostics {
        let modal_rms = if self.total_samples > 0 {
            (self.modal_rms_sq_sum / (self.total_samples as f64)).sqrt()
        } else {
            0.0
        };
        let sizzle_rms = if self.total_samples > 0 {
            (self.sizzle_rms_sq_sum / (self.total_samples as f64)).sqrt()
        } else {
            0.0
        };
        SizzleDiagnostics {
            enabled: self.active,
            sizzle_type: self.cfg.sizzle_type.as_str().into(),
            sizzle_mode: self.cfg.sizzle_mode.as_str().into(),
            sizzle_amount: self.cfg.sizzle_amount,
            contact_count: self.k_pts,
            passive_damping_1_s: self.extra_damp_1_s,
            total_collisions: self.total_collisions,
            re_excite_energy: self.re_excite_energy,
            sizzle_direct_rms_ratio: sizzle_rms / modal_rms.max(1e-12),
            seed: self.cfg.seed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizzle_presets_and_bounds_validate() {
        for name in &["off", "rivet_mild", "rivet_medium", "chain"] {
            let c = SizzleConfig::from_preset_name(name).unwrap();
            c.validate().unwrap();
        }
        let mut bad = SizzleConfig::rivet_medium(1);
        bad.re_excitation_ratio = 0.9;
        assert!(bad.validate().is_err());
    }
}
