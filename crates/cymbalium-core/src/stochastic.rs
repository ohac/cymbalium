//! Stochastic Dynamics & Musical Timbre Enhancement Layer (Mechanisms A–E).
//!
//! Faithfully ports `cymbal_lab.stochastic` in `f64` scalar precision with strict
//! block-size invariance (fixed internal control quantum `control_block_samples = 48`):
//!
//! - **Mechanism A (Noise Resonator Excitation)**: White / Pink (3-pole Kellet IIR) /
//!   3-Band Butterworth bandpass noise driving 1–4 spatial locations via either a
//!   fixed post-strike exponential envelope or a strictly bounded vibration-energy-coupled
//!   drive (anti-feedback ceiling prevents self-sustained oscillation).
//! - **Mechanism B (Strike Parameter Micro-Variation)**: Stateless event-index-keyed
//!   `SplitMix64` micro-jitter of strike radius, angle, velocity, Hertz stiffness, and
//!   restitution (bit-exact match with Python `stochastic._apply_strike_micro_variation`).
//! - **Mechanism C (Smooth Ornstein–Uhlenbeck Modal Drift)**: Independent (`drift_shared_fraction = 0.0`,
//!   CY5.5 Supplement S01/S02) or shared-blended AR(1) micro-drift of modal frequencies and
//!   decay rates with state-preserving ZOH pole updates.
//! - **Mechanism D (Energy-Conserving Orthogonal Givens Diffusion)**: Alternating even/odd
//!   adjacent-mode 2D orthogonal rotations `R(theta)`. Supports both:
//!   - `GivensMode::StandardComplexState`: preserves `||z||^2` exactly (matches physical
//!     mechanical energy `2*E_k` to `O(1/Q_k) ~ 0.1%` for weakly damped cymbal modes, exact
//!     match with Python `stochastic.py`).
//!   - `GivensMode::EnergyCanonical`: transforms into exact energy-canonical coordinates
//!     `u_k = q_dot_k + i*omega_{0,k}*q_k` (`|u_k|^2 == 2*E_k` identically) before rotating,
//!     preserving exact physical mechanical energy `E_a + E_b` even under strong damping.
//!
//!   Rotations are gated to zero during Choke.
//! - **Mechanism E (Direct Band-Limited Metallic Shimmer)**: 3rd-order Butterworth bandpass
//!   (`4.8–16 kHz`) strictly gated by HF modal RMS (`f >= 4 kHz`), strike `velocity^1.6` wash
//!   envelope, and Choke (exact `0.0` at rest and after Choke).
//!
//! Explicit Physical vs Empirical Classification:
//! Mechanisms A–E are stochastic / empirical DSP approximations layered atop the physical
//! Sanders–Koiter shell modal bank, NOT exact solutions of continuum PDEs.

use crate::error::{CymbaliumError, Result};
use crate::filter::{butter_bandpass_sos, PinkIirFilter, SosFilter, ThreeBandNoiseFilter};
use crate::hertz::HertzStickParams;
use crate::json::JsonValue;
use crate::mode_bank::ModeBank;
use crate::prng::{
    event_uniform_signed, Xoshiro256PlusPlus, DOMAIN_DIRECT_SHIMMER, DOMAIN_GIVENS_DIFFUSION,
    DOMAIN_INSTRUMENT_DRIFT, DOMAIN_NOISE_EXCITATION,
};
use crate::strike::StrikeEvent;

/// Color spectrum for Mechanism A resonator excitation noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseColor {
    White,
    Pink,
    BandLimited,
}

impl NoiseColor {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "white" => Ok(Self::White),
            "pink" => Ok(Self::Pink),
            "band_limited" | "band-limited" | "3band" => Ok(Self::BandLimited),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown noise_color '{other}' (expected 'white', 'pink', or 'band_limited')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::White => "white",
            Self::Pink => "pink",
            Self::BandLimited => "band_limited",
        }
    }
}

/// Drive envelope mode for Mechanism A resonator excitation noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseDriveMode {
    FixedEnvelope,
    EnergyCoupled,
}

impl NoiseDriveMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fixed_envelope" | "fixed-envelope" | "fixed" => Ok(Self::FixedEnvelope),
            "energy_coupled" | "energy-coupled" | "coupled" => Ok(Self::EnergyCoupled),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown noise_drive_mode '{other}' (expected 'fixed_envelope' or 'energy_coupled')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::FixedEnvelope => "fixed_envelope",
            Self::EnergyCoupled => "energy_coupled",
        }
    }
}

/// Coordinate basis for Mechanism D orthogonal Givens rotations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GivensMode {
    /// Rotate complex ZOH state `z_k` directly: preserves `||z||^2` identically and matches
    /// physical energy `E_k` to `O(1/Q_k)` for weakly damped modes (exact Python parity).
    StandardComplexState,
    /// Rotate energy-canonical state `u_k = q_dot_k + i*omega_{0,k}*q_k`: preserves physical
    /// mechanical energy `sum_k 0.5*(q_dot_k^2 + omega_{0,k}^2*q_k^2)` identically even at low Q.
    EnergyCanonical,
}

impl GivensMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "standard" | "standard_complex_state" | "state_norm" => Ok(Self::StandardComplexState),
            "energy_canonical" | "energy-canonical" | "exact_energy" => Ok(Self::EnergyCanonical),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown givens_mode '{other}' (expected 'standard' or 'energy_canonical')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::StandardComplexState => "standard_complex_state",
            Self::EnergyCanonical => "energy_canonical",
        }
    }
}

/// Configuration for Mechanisms A–E.
///
/// When `enabled == false`, the synthesis engine bypasses all stochastic layers completely
/// for bit-for-bit CY6a/deterministic parity.
#[derive(Debug, Clone, PartialEq)]
pub struct StochasticConfig {
    pub enabled: bool,
    /// Master multiplier for Mechanisms A, C, D, E (and B) in `[0.0, 1.5]`.
    pub randomness: f64,
    /// Mechanism A: resonator noise excitation strength `[0.0, 1.5]`.
    pub excitation_noise: f64,
    /// Mechanism B: strike parameter micro-variation strength `[0.0, 1.5]`.
    pub strike_variation: f64,
    /// Mechanism C: smooth OU modal freq/decay drift strength `[0.0, 1.5]`.
    pub modal_drift: f64,
    /// Mechanism D: orthogonal Givens diffusion strength `[0.0, 1.5]`.
    pub modal_diffusion: f64,
    /// Mechanism E: direct band-limited HF metallic shimmer mix `[0.0, 1.5]`.
    pub shimmer: f64,
    /// Convenience macro boosting wash excitation, diffusion, and shimmer `[0.0, 1.0]`.
    pub wash: f64,

    // Mechanism A controls
    pub noise_color: NoiseColor,
    pub noise_drive_mode: NoiseDriveMode,
    pub noise_band_gains: [f64; 3],
    pub noise_num_points: usize,
    pub noise_fixed_tau_s: f64,
    pub noise_energy_ceiling: f64,

    // Mechanism C controls
    /// `0.0` = strictly independent per-mode OU drift (CY5.5 S01/S02), `1.0` = shared coherent.
    pub drift_shared_fraction: f64,
    pub drift_max_freq_rel: f64,
    pub drift_max_decay_rel: f64,
    pub drift_tau_s: f64,

    // Mechanism D controls
    pub diffusion_max_angle_rad: f64,
    pub givens_mode: GivensMode,

    // Mechanism E controls
    pub shimmer_band_hz: [f64; 2],

    // Separated deterministic seeds (CY6-rust-contract.md)
    pub instrument_seed: u64,
    pub performance_seed: u64,
    pub noise_seed: u64,

    /// Fixed internal control quantum (48 samples = 1.0 ms @ 48 kHz) for block-size invariance.
    pub control_block_samples: usize,
}

impl Default for StochasticConfig {
    fn default() -> Self {
        Self::off()
    }
}

impl StochasticConfig {
    /// Disabled stochastic layer (guarantees bit-exact bypass).
    pub fn off() -> Self {
        Self {
            enabled: false,
            randomness: 1.0,
            excitation_noise: 0.0,
            strike_variation: 0.0,
            modal_drift: 0.0,
            modal_diffusion: 0.0,
            shimmer: 0.0,
            wash: 0.0,
            noise_color: NoiseColor::BandLimited,
            noise_drive_mode: NoiseDriveMode::EnergyCoupled,
            noise_band_gains: [0.12, 0.35, 1.0],
            noise_num_points: 3,
            noise_fixed_tau_s: 0.35,
            noise_energy_ceiling: 0.22,
            drift_shared_fraction: 0.15,
            drift_max_freq_rel: 0.0014,
            drift_max_decay_rel: 0.08,
            drift_tau_s: 0.22,
            diffusion_max_angle_rad: 0.045,
            givens_mode: GivensMode::StandardComplexState,
            shimmer_band_hz: [4800.0, 16_000.0],
            instrument_seed: 101,
            performance_seed: 202,
            noise_seed: 303,
            control_block_samples: 48,
        }
    }

    /// CY5.5 Ride Weak (`R02`, `randomness = 0.35`).
    pub fn mild() -> Self {
        Self {
            enabled: true,
            randomness: 0.35,
            excitation_noise: 0.40,
            strike_variation: 0.45,
            modal_drift: 0.40,
            modal_diffusion: 0.65,
            shimmer: 0.30,
            ..Self::off()
        }
    }

    /// CY5.5 Ride Medium (`R03` / `R06` / `R07` / `R08`, `randomness = 0.65`).
    pub fn medium() -> Self {
        Self {
            enabled: true,
            randomness: 0.65,
            excitation_noise: 0.40,
            strike_variation: 0.45,
            modal_drift: 0.45,
            modal_diffusion: 0.65,
            shimmer: 0.35,
            ..Self::off()
        }
    }

    /// CY5.5 Ride Strong (`R04`, `randomness = 1.00`).
    pub fn strong() -> Self {
        Self {
            enabled: true,
            randomness: 1.00,
            excitation_noise: 0.50,
            strike_variation: 0.55,
            modal_drift: 0.55,
            modal_diffusion: 0.80,
            shimmer: 0.45,
            ..Self::off()
        }
    }

    /// CY5.5 Final Supplement Independent OU Modal Drift ONLY (`S01` / `S02`).
    pub fn independent_ou_only() -> Self {
        Self {
            enabled: true,
            randomness: 1.0,
            modal_drift: 0.65,
            drift_shared_fraction: 0.0,
            ..Self::off()
        }
    }

    /// CY5.5 Orthogonal Givens Diffusion ONLY (`R05`, zero added excitation energy).
    pub fn givens_only() -> Self {
        Self {
            enabled: true,
            randomness: 1.0,
            modal_diffusion: 0.75,
            ..Self::off()
        }
    }

    /// CY5.5 16" Thin Crash Stochastic Wash/Shimmer/Diffusion (`K02` / `K03`).
    pub fn crash_thin() -> Self {
        Self {
            enabled: true,
            randomness: 0.85,
            excitation_noise: 0.55,
            strike_variation: 0.35,
            modal_drift: 0.45,
            modal_diffusion: 0.80,
            shimmer: 0.60,
            wash: 0.70,
            noise_band_gains: [0.08, 0.30, 1.0],
            noise_num_points: 4,
            shimmer_band_hz: [4500.0, 16_500.0],
            ..Self::off()
        }
    }

    /// CY5.5 18" Medium Crash Mild Stochastic (`K04`).
    pub fn crash_medium() -> Self {
        Self {
            enabled: true,
            randomness: 0.50,
            excitation_noise: 0.35,
            strike_variation: 0.25,
            modal_drift: 0.35,
            modal_diffusion: 0.55,
            shimmer: 0.35,
            wash: 0.40,
            noise_band_gains: [0.10, 0.35, 1.0],
            noise_num_points: 3,
            ..Self::off()
        }
    }

    /// Look up a named built-in stochastic preset (`off`, `mild`/`weak`, `medium`, `strong`,
    /// `drift-only`/`independent-ou`, `givens-only`, `crash-thin`, `crash-medium`).
    pub fn from_preset_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::off()),
            "mild" | "weak" => Ok(Self::mild()),
            "medium" | "med" => Ok(Self::medium()),
            "strong" => Ok(Self::strong()),
            "drift-only" | "drift_only" | "independent-ou" | "independent_ou" | "ou-only" => {
                Ok(Self::independent_ou_only())
            }
            "givens-only" | "givens_only" => Ok(Self::givens_only()),
            "crash-thin" | "crash_thin" | "crash16" => Ok(Self::crash_thin()),
            "crash-medium" | "crash_medium" | "crash18" => Ok(Self::crash_medium()),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown stochastic preset '{other}' (expected off, mild, medium, strong, drift-only, givens-only, crash-thin, crash-medium)"
            ))),
        }
    }

    /// Parse a `StochasticConfig` from a JSON object (optional `"preset"` base + field overrides).
    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        let map = obj.as_object().ok_or_else(|| {
            CymbaliumError::Json("stochastic config must be a JSON object".into())
        })?;

        let mut cfg = if let Some(preset_name) = obj.opt_str("preset")? {
            Self::from_preset_name(preset_name)?
        } else {
            Self::off()
        };

        // Reject unsupported future features explicitly if specified in JSON
        for unsupported in &[
            "sizzle",
            "brush",
            "mallet",
            "external_audio",
            "nonlinear_sav",
        ] {
            if map.contains_key(*unsupported) {
                return Err(CymbaliumError::UnsupportedFeature(format!(
                    "stochastic config field '{unsupported}' is not implemented in CY6b (scheduled for CY6c)"
                )));
            }
        }

        if let Some(v) = obj.opt_bool("enabled")? {
            cfg.enabled = v;
        }
        if let Some(v) = obj.opt_f64("randomness")? {
            cfg.randomness = v;
        }
        if let Some(v) = obj.opt_f64("excitation_noise")? {
            cfg.excitation_noise = v;
        }
        if let Some(v) = obj.opt_f64("strike_variation")? {
            cfg.strike_variation = v;
        }
        if let Some(v) = obj.opt_f64("modal_drift")? {
            cfg.modal_drift = v;
        }
        if let Some(v) = obj.opt_f64("modal_diffusion")? {
            cfg.modal_diffusion = v;
        }
        if let Some(v) = obj.opt_f64("shimmer")? {
            cfg.shimmer = v;
        }
        if let Some(v) = obj.opt_f64("wash")? {
            cfg.wash = v;
        }
        if let Some(s) = obj.opt_str("noise_color")? {
            cfg.noise_color = NoiseColor::parse(s)?;
        }
        if let Some(s) = obj.opt_str("noise_drive_mode")? {
            cfg.noise_drive_mode = NoiseDriveMode::parse(s)?;
        }
        if let Some(arr_v) = obj.get("noise_band_gains") {
            let arr = arr_v.as_array().ok_or_else(|| {
                CymbaliumError::Json("noise_band_gains must be a 3-element number array".into())
            })?;
            if arr.len() != 3 {
                return Err(CymbaliumError::Json(
                    "noise_band_gains must have exactly 3 elements [low, mid, high]".into(),
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                cfg.noise_band_gains[i] = item.as_f64().ok_or_else(|| {
                    CymbaliumError::Json(format!("noise_band_gains[{i}] must be a finite number"))
                })?;
            }
        }
        if let Some(v) = obj.opt_u64("noise_num_points")? {
            cfg.noise_num_points = v as usize;
        }
        if let Some(v) = obj.opt_f64("noise_fixed_tau_s")? {
            cfg.noise_fixed_tau_s = v;
        }
        if let Some(v) = obj.opt_f64("noise_energy_ceiling")? {
            cfg.noise_energy_ceiling = v;
        }
        if let Some(v) = obj.opt_f64("drift_shared_fraction")? {
            cfg.drift_shared_fraction = v;
        }
        if let Some(v) = obj.opt_f64("drift_max_freq_rel")? {
            cfg.drift_max_freq_rel = v;
        }
        if let Some(v) = obj.opt_f64("drift_max_decay_rel")? {
            cfg.drift_max_decay_rel = v;
        }
        if let Some(v) = obj.opt_f64("drift_tau_s")? {
            cfg.drift_tau_s = v;
        }
        if let Some(v) = obj.opt_f64("diffusion_max_angle_rad")? {
            cfg.diffusion_max_angle_rad = v;
        }
        if let Some(s) = obj.opt_str("givens_mode")? {
            cfg.givens_mode = GivensMode::parse(s)?;
        }
        if let Some(arr_v) = obj.get("shimmer_band_hz") {
            let arr = arr_v.as_array().ok_or_else(|| {
                CymbaliumError::Json("shimmer_band_hz must be a 2-element number array".into())
            })?;
            if arr.len() != 2 {
                return Err(CymbaliumError::Json(
                    "shimmer_band_hz must have exactly 2 elements [low_hz, high_hz]".into(),
                ));
            }
            for (i, item) in arr.iter().enumerate() {
                cfg.shimmer_band_hz[i] = item.as_f64().ok_or_else(|| {
                    CymbaliumError::Json(format!("shimmer_band_hz[{i}] must be a finite number"))
                })?;
            }
        }
        if let Some(v) = obj.opt_u64("instrument_seed")? {
            cfg.instrument_seed = v;
        }
        if let Some(v) = obj.opt_u64("performance_seed")? {
            cfg.performance_seed = v;
        }
        if let Some(v) = obj.opt_u64("noise_seed")? {
            cfg.noise_seed = v;
        }
        if let Some(v) = obj.opt_u64("control_block_samples")? {
            cfg.control_block_samples = v as usize;
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Strictly validate all stochastic parameter bounds and finiteness.
    pub fn validate(&self) -> Result<()> {
        let check_range = |name: &str, v: f64, lo: f64, hi: f64| -> Result<()> {
            if !v.is_finite() || !(lo..=hi).contains(&v) {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "stochastic.{name} must be finite and in [{lo}, {hi}], got {v}"
                )));
            }
            Ok(())
        };

        check_range("randomness", self.randomness, 0.0, 1.5)?;
        check_range("excitation_noise", self.excitation_noise, 0.0, 1.5)?;
        check_range("strike_variation", self.strike_variation, 0.0, 1.5)?;
        check_range("modal_drift", self.modal_drift, 0.0, 1.5)?;
        check_range("modal_diffusion", self.modal_diffusion, 0.0, 1.5)?;
        check_range("shimmer", self.shimmer, 0.0, 1.5)?;
        check_range("wash", self.wash, 0.0, 1.0)?;

        for (i, &g) in self.noise_band_gains.iter().enumerate() {
            if !g.is_finite() || !(0.0..=10.0).contains(&g) {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "stochastic.noise_band_gains[{i}] must be in [0.0, 10.0], got {g}"
                )));
            }
        }
        if !(1..=4).contains(&self.noise_num_points) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "stochastic.noise_num_points must be in 1..=4, got {}",
                self.noise_num_points
            )));
        }
        check_range("noise_fixed_tau_s", self.noise_fixed_tau_s, 0.01, 10.0)?;
        check_range("noise_energy_ceiling", self.noise_energy_ceiling, 0.0, 1.0)?;
        check_range(
            "drift_shared_fraction",
            self.drift_shared_fraction,
            0.0,
            1.0,
        )?;
        check_range("drift_max_freq_rel", self.drift_max_freq_rel, 0.0, 0.01)?;
        check_range("drift_max_decay_rel", self.drift_max_decay_rel, 0.0, 0.5)?;
        check_range("drift_tau_s", self.drift_tau_s, 0.02, 10.0)?;
        check_range(
            "diffusion_max_angle_rad",
            self.diffusion_max_angle_rad,
            0.0,
            0.5,
        )?;

        let [f_lo, f_hi] = self.shimmer_band_hz;
        if !f_lo.is_finite() || !f_hi.is_finite() || f_lo < 200.0 || f_hi <= f_lo {
            return Err(CymbaliumError::InvalidParameter(format!(
                "stochastic.shimmer_band_hz [{f_lo}, {f_hi}] is invalid"
            )));
        }
        if !(8..=512).contains(&self.control_block_samples) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "stochastic.control_block_samples must be in 8..=512, got {}",
                self.control_block_samples
            )));
        }
        Ok(())
    }

    /// Effective Mechanism A strength.
    #[inline]
    pub fn effective_excitation_noise(&self) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        let rm = self.randomness.clamp(0.0, 1.5);
        let w = self.wash.clamp(0.0, 1.0);
        (rm * (self.excitation_noise + 0.55 * w)).clamp(0.0, 1.5)
    }

    /// Effective Mechanism B strength.
    #[inline]
    pub fn effective_strike_variation(&self) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        (self.randomness.clamp(0.0, 1.5) * self.strike_variation).clamp(0.0, 1.5)
    }

    /// Effective Mechanism C strength.
    #[inline]
    pub fn effective_modal_drift(&self) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        (self.randomness.clamp(0.0, 1.5) * self.modal_drift).clamp(0.0, 1.5)
    }

    /// Effective Mechanism D strength.
    #[inline]
    pub fn effective_modal_diffusion(&self) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        let rm = self.randomness.clamp(0.0, 1.5);
        let w = self.wash.clamp(0.0, 1.0);
        (rm * (self.modal_diffusion + 0.65 * w)).clamp(0.0, 1.5)
    }

    /// Effective Mechanism E strength.
    #[inline]
    pub fn effective_shimmer(&self) -> f64 {
        if !self.enabled {
            return 0.0;
        }
        let rm = self.randomness.clamp(0.0, 1.5);
        let w = self.wash.clamp(0.0, 1.0);
        (rm * (self.shimmer + 0.45 * w)).clamp(0.0, 1.5)
    }
}

/// Apply Mechanism B (stateless SplitMix64 event-index-keyed strike micro-variation).
///
/// Exact bit-for-bit match with Python `cymbal_lab.stochastic._apply_strike_micro_variation`!
pub fn apply_strike_micro_variation(
    event: &StrikeEvent,
    event_index: usize,
    base_stick: &HertzStickParams,
    cfg: &StochasticConfig,
) -> (StrikeEvent, HertzStickParams) {
    let amt = cfg.effective_strike_variation();
    if amt <= 1e-9 || event.velocity <= 0.0 {
        return (event.clone(), base_stick.clone());
    }

    let seed = cfg.performance_seed;
    let idx = event_index as u64;
    let u_r = event_uniform_signed(seed, idx, 1);
    let u_th = event_uniform_signed(seed, idx, 2);
    let u_v = event_uniform_signed(seed, idx, 3);
    let u_k = event_uniform_signed(seed, idx, 4);
    let u_e = event_uniform_signed(seed, idx, 5);

    let r_lim = if event.position_name.as_deref() == Some("bell") || event.radius_norm < 0.25 {
        0.015
    } else {
        0.032
    };
    let r_new = (event.radius_norm + amt * r_lim * u_r).clamp(0.08, 0.98);
    let th_new = event.angle_rad + amt * 0.22 * u_th;
    let v_new = (event.velocity * (1.0 + amt * 0.045 * u_v)).clamp(0.02, 1.0);
    let k_new = base_stick.contact_stiffness_base * (1.0 + amt * 0.14 * u_k);
    let e_new = (base_stick.restitution_coeff + amt * 0.05 * u_e).clamp(0.25, 0.92);

    let varied_ev = StrikeEvent {
        time_s: event.time_s,
        radius_norm: r_new,
        angle_rad: th_new,
        velocity: v_new,
        stick_hardness: event.stick_hardness,
        position_name: event.position_name.clone(),
    };
    let mut varied_stick = base_stick.clone();
    varied_stick.contact_stiffness_base = k_new;
    varied_stick.restitution_coeff = e_new;

    (varied_ev, varied_stick)
}

/// Summary diagnostics emitted by the stochastic DSP runtime.
#[derive(Debug, Clone, Default)]
pub struct StochasticDiagnostics {
    pub enabled: bool,
    pub strike_energy_in: f64,
    pub noise_energy_in: f64,
    pub added_excitation_energy_ratio: f64,
    pub modal_rms_sq_sum: f64,
    pub direct_rms_sq_sum: f64,
    pub total_samples: u64,
    pub direct_noise_rms_ratio: f64,
    pub mean_effective_mode_count: f64,
    pub max_givens_rel_norm_err: f64,
    pub max_givens_rel_energy_err: f64,
}

impl StochasticDiagnostics {
    pub(crate) fn finalize_ratios(&mut self, eff_sum: f64, eff_count: u64) {
        self.added_excitation_energy_ratio =
            self.noise_energy_in / self.strike_energy_in.max(1e-20);
        let modal_rms = if self.total_samples > 0 {
            (self.modal_rms_sq_sum / (self.total_samples as f64)).sqrt()
        } else {
            0.0
        };
        let direct_rms = if self.total_samples > 0 {
            (self.direct_rms_sq_sum / (self.total_samples as f64)).sqrt()
        } else {
            0.0
        };
        self.direct_noise_rms_ratio = direct_rms / modal_rms.max(1e-12);
        self.mean_effective_mode_count = if eff_count > 0 {
            eff_sum / (eff_count as f64)
        } else {
            0.0
        };
    }
}

/// Per-point colored noise streaming generator for Mechanism A.
#[derive(Debug, Clone)]
enum PointNoiseFilter {
    White,
    Pink(PinkIirFilter),
    BandLimited(ThreeBandNoiseFilter),
}

impl PointNoiseFilter {
    fn new(color: NoiseColor, sample_rate: f64, band_gains: [f64; 3]) -> Result<Self> {
        match color {
            NoiseColor::White => Ok(Self::White),
            NoiseColor::Pink => Ok(Self::Pink(PinkIirFilter::new())),
            NoiseColor::BandLimited => Ok(Self::BandLimited(ThreeBandNoiseFilter::new(
                sample_rate,
                band_gains,
            )?)),
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        match self {
            Self::White => x,
            Self::Pink(f) => f.process(x),
            Self::BandLimited(f) => f.process(x),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::White => {}
            Self::Pink(f) => f.reset(),
            Self::BandLimited(f) => f.reset(),
        }
    }
}

/// Stateful streaming runtime for Mechanisms A, C, D, and E.
///
/// Advances strictly on fixed internal control quanta (`control_block_samples = 48`) so
/// output is 100% bit-for-bit independent of host `render_block` buffer partitioning.
#[derive(Debug, Clone)]
pub(crate) struct StochasticRuntime {
    cfg: StochasticConfig,
    sample_rate: u32,
    dt: f64,
    mode_count: usize,

    // Effective strengths
    exc_amt: f64,
    drift_amt: f64,
    diff_amt: f64,
    shim_amt: f64,

    // Quantum tracking
    quantum_len: usize,
    quantum_idx: u64,
    sample_in_quantum: usize,

    // Separated domain-tagged PRNGs
    rng_inst: Xoshiro256PlusPlus,
    rng_exc: Xoshiro256PlusPlus,
    rng_diff: Xoshiro256PlusPlus,
    rng_shim: Xoshiro256PlusPlus,

    // Exact 2-pole streaming post-strike wash envelope (matches Python strike_env_fixed!)
    env_slow: f64,
    env_fast: f64,
    env_slow_decay: f64,
    env_fast_decay: f64,
    env_choke_decay: f64,

    // Mechanism A: spatial excitation points
    point_filters: Vec<PointNoiseFilter>,
    point_drives: Vec<Vec<f64>>, // P x M_active
    point_scale: f64,
    cached_exc_gain: f64,
    /// Gram matrix `G[p][q] = sum_k drive_p[k] * drive_q[k]` (row-major 4x4) for span energy diagnostics.
    drive_gram: [f64; 16],

    // Mechanism C: Ornstein–Uhlenbeck AR(1) state
    ou_alpha: f64,
    ou_sigma: f64,
    u_shared_f: f64,
    u_shared_d: f64,
    u_freq: Vec<f64>,
    u_decay: Vec<f64>,
    a_cur_re: Vec<f64>,
    a_cur_im: Vec<f64>,
    b_cur_re: Vec<f64>,
    b_cur_im: Vec<f64>,

    // Mechanism E: direct HF shimmer bandpass filter
    shimmer_filter: Option<SosFilter>,
    shimmer_norm_scale: f64,
    hi_mask: Vec<bool>,
    cached_z_hi_rms: f64,

    // Diagnostics accumulators
    pub(crate) diag: StochasticDiagnostics,
    eff_mode_sum: f64,
    eff_mode_samples: u64,
}

impl StochasticRuntime {
    const E_REF: f64 = 0.08;

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cfg: StochasticConfig,
        bank: &ModeBank,
        active_indices: &[usize],
        sample_rate: u32,
        a0_re: &[f64],
        a0_im: &[f64],
        b0_re: &[f64],
        b0_im: &[f64],
    ) -> Result<Self> {
        cfg.validate()?;
        let sr_f = sample_rate as f64;
        let dt = 1.0 / sr_f;
        let m = active_indices.len();

        let exc_amt = cfg.effective_excitation_noise();
        let drift_amt = cfg.effective_modal_drift();
        let diff_amt = cfg.effective_modal_diffusion();
        let shim_amt = cfg.effective_shimmer();

        let wash_amt = cfg.wash.clamp(0.0, 1.0);
        let tau_d = cfg.noise_fixed_tau_s * (0.7 + 0.8 * wash_amt);
        let tau_a = 0.008_f64;
        let env_slow_decay = (-dt / tau_d).exp();
        let env_fast_decay = (-dt * (1.0 / tau_d + 1.0 / tau_a)).exp();
        let env_choke_decay = (-36.0 * dt).exp();

        // Mechanism A: 1..4 spatial points (exact same coordinates as stochastic.py)
        let n_pts = cfg.noise_num_points.clamp(1, 4);
        let r_pts = [0.62_f64, 0.84, 0.45, 0.92];
        let th_pts = [0.31_f64, 1.88, 3.47, 5.02];
        let mut point_filters = Vec::new();
        let mut point_drives = Vec::new();
        if exc_amt > 1e-9 {
            for pt in 0..n_pts {
                point_filters.push(PointNoiseFilter::new(
                    cfg.noise_color,
                    sr_f,
                    cfg.noise_band_gains,
                )?);
                let sp = bank.spatial_response(r_pts[pt], th_pts[pt]);
                let mut drv = Vec::with_capacity(m);
                for &orig_k in active_indices {
                    drv.push(sp[orig_k] * bank.excitation_gains[orig_k]);
                }
                point_drives.push(drv);
            }
        }
        let point_scale = 1.0 / (n_pts as f64).sqrt();
        let mut drive_gram = [0.0_f64; 16];
        for p in 0..point_drives.len() {
            for q in 0..point_drives.len() {
                drive_gram[p * 4 + q] = point_drives[p]
                    .iter()
                    .zip(&point_drives[q])
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }

        // Mechanism C: OU AR(1) coefficients
        let dt_blk = (cfg.control_block_samples as f64) * dt;
        let ou_alpha = (-dt_blk / cfg.drift_tau_s.max(0.02)).exp();
        let ou_sigma = (1.0 - ou_alpha * ou_alpha).max(0.0).sqrt();

        // Mechanism E: 3rd-order Butterworth bandpass shimmer filter
        let nyq = 0.5 * sr_f;
        let (shimmer_filter, shimmer_norm_scale) = if shim_amt > 1e-9 {
            let f_lo = cfg.shimmer_band_hz[0].max(400.0);
            let f_hi = cfg.shimmer_band_hz[1].min(nyq * 0.94);
            if f_hi > f_lo {
                let sos = butter_bandpass_sos(3, f_lo, f_hi, sr_f)?;
                let rms = sos.white_noise_rms_gain(4096);
                (Some(sos), 1.0 / rms)
            } else {
                (None, 0.0)
            }
        } else {
            (None, 0.0)
        };

        let mut hi_mask = Vec::with_capacity(m);
        for &orig_k in active_indices {
            hi_mask.push(bank.frequencies_hz[orig_k] >= 4000.0);
        }

        let rng_inst =
            Xoshiro256PlusPlus::from_seed_and_domain(cfg.instrument_seed, DOMAIN_INSTRUMENT_DRIFT);
        let rng_exc =
            Xoshiro256PlusPlus::from_seed_and_domain(cfg.noise_seed, DOMAIN_NOISE_EXCITATION);
        let rng_diff =
            Xoshiro256PlusPlus::from_seed_and_domain(cfg.noise_seed, DOMAIN_GIVENS_DIFFUSION);
        let rng_shim =
            Xoshiro256PlusPlus::from_seed_and_domain(cfg.noise_seed, DOMAIN_DIRECT_SHIMMER);

        let diag = StochasticDiagnostics {
            enabled: cfg.enabled,
            ..StochasticDiagnostics::default()
        };

        Ok(Self {
            quantum_len: cfg.control_block_samples,
            cfg,
            sample_rate,
            dt,
            mode_count: m,
            exc_amt,
            drift_amt,
            diff_amt,
            shim_amt,
            quantum_idx: 0,
            sample_in_quantum: 0,
            rng_inst,
            rng_exc,
            rng_diff,
            rng_shim,
            env_slow: 0.0,
            env_fast: 0.0,
            env_slow_decay,
            env_fast_decay,
            env_choke_decay,
            point_filters,
            point_drives,
            point_scale,
            cached_exc_gain: 0.0,
            drive_gram,
            ou_alpha,
            ou_sigma,
            u_shared_f: 0.0,
            u_shared_d: 0.0,
            u_freq: vec![0.0; m],
            u_decay: vec![0.0; m],
            a_cur_re: a0_re.to_vec(),
            a_cur_im: a0_im.to_vec(),
            b_cur_re: b0_re.to_vec(),
            b_cur_im: b0_im.to_vec(),
            shimmer_filter,
            shimmer_norm_scale,
            hi_mask,
            cached_z_hi_rms: 0.0,
            diag,
            eff_mode_sum: 0.0,
            eff_mode_samples: 0,
        })
    }

    pub(crate) fn reset(&mut self, a0_re: &[f64], a0_im: &[f64], b0_re: &[f64], b0_im: &[f64]) {
        self.quantum_idx = 0;
        self.sample_in_quantum = 0;
        self.rng_inst = Xoshiro256PlusPlus::from_seed_and_domain(
            self.cfg.instrument_seed,
            DOMAIN_INSTRUMENT_DRIFT,
        );
        self.rng_exc =
            Xoshiro256PlusPlus::from_seed_and_domain(self.cfg.noise_seed, DOMAIN_NOISE_EXCITATION);
        self.rng_diff =
            Xoshiro256PlusPlus::from_seed_and_domain(self.cfg.noise_seed, DOMAIN_GIVENS_DIFFUSION);
        self.rng_shim =
            Xoshiro256PlusPlus::from_seed_and_domain(self.cfg.noise_seed, DOMAIN_DIRECT_SHIMMER);
        self.env_slow = 0.0;
        self.env_fast = 0.0;
        for pf in &mut self.point_filters {
            pf.reset();
        }
        self.cached_exc_gain = 0.0;
        self.u_shared_f = 0.0;
        self.u_shared_d = 0.0;
        self.u_freq.fill(0.0);
        self.u_decay.fill(0.0);
        self.a_cur_re.copy_from_slice(a0_re);
        self.a_cur_im.copy_from_slice(a0_im);
        self.b_cur_re.copy_from_slice(b0_re);
        self.b_cur_im.copy_from_slice(b0_im);
        if let Some(sf) = &mut self.shimmer_filter {
            sf.reset();
        }
        self.cached_z_hi_rms = 0.0;
        self.diag = StochasticDiagnostics {
            enabled: self.cfg.enabled,
            ..StochasticDiagnostics::default()
        };
        self.eff_mode_sum = 0.0;
        self.eff_mode_samples = 0;
    }

    /// Notify the streaming wash envelope of a strike onset with `velocity`.
    #[inline]
    pub(crate) fn on_strike_onset(&mut self, velocity: f64) {
        if velocity > 0.0 {
            let amp = velocity.powf(1.6);
            self.env_slow += amp;
            self.env_fast += amp;
        }
    }

    /// Perform fixed-quantum control updates (Mechanisms C, D, and energy gating for A & E).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn maybe_update_quantum(
        &mut self,
        choked: bool,
        z_re: &mut [f64],
        z_im: &mut [f64],
        omega_0: &[f64],
        omega_d: &[f64],
        sigma_0: &[f64],
    ) {
        if self.sample_in_quantum != 0 {
            return;
        }

        let m = self.mode_count;
        let mut z_norm_sq = 0.0_f64;
        let mut z_hi_sq = 0.0_f64;
        for k in 0..m {
            let e_k = z_re[k] * z_re[k] + z_im[k] * z_im[k];
            z_norm_sq += e_k;
            if self.hi_mask[k] {
                z_hi_sq += e_k;
            }
        }
        let z_rms = z_norm_sq.sqrt();
        self.cached_z_hi_rms = if self.shim_amt > 1e-9 && z_norm_sq > 1e-14 {
            z_hi_sq.sqrt()
        } else {
            0.0
        };

        // Effective mode count (participation ratio) every 20 quanta
        if self.quantum_idx.is_multiple_of(20) && z_norm_sq > 1e-10 {
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            for k in 0..m {
                let e_k = z_re[k] * z_re[k] + z_im[k] * z_im[k];
                s1 += e_k;
                s2 += e_k * e_k;
            }
            if s2 > 1e-30 {
                self.eff_mode_sum += (s1 * s1) / s2;
                self.eff_mode_samples += 1;
            }
        }

        // Mechanism C: Smooth correlated Ornstein–Uhlenbeck modal frequency & decay drift
        if self.drift_amt > 1e-9 {
            let a_ou = self.ou_alpha;
            let s_ou = self.ou_sigma;
            let sh = self.cfg.drift_shared_fraction.clamp(0.0, 1.0);
            let ind = 1.0 - sh;

            self.u_shared_f = a_ou * self.u_shared_f + s_ou * self.rng_inst.next_normal_f64();
            self.u_shared_d = a_ou * self.u_shared_d + s_ou * self.rng_inst.next_normal_f64();
            for k in 0..m {
                self.u_freq[k] = a_ou * self.u_freq[k] + s_ou * self.rng_inst.next_normal_f64();
            }
            for k in 0..m {
                self.u_decay[k] = a_ou * self.u_decay[k] + s_ou * self.rng_inst.next_normal_f64();
            }

            let dt = self.dt;
            let f_scale = self.drift_amt * self.cfg.drift_max_freq_rel;
            let d_scale = self.drift_amt * self.cfg.drift_max_decay_rel;

            for k in 0..m {
                let df_rel =
                    (f_scale * (sh * self.u_shared_f + ind * self.u_freq[k])).clamp(-0.004, 0.004);
                let dd_rel =
                    (d_scale * (sh * self.u_shared_d + ind * self.u_decay[k])).clamp(-0.25, 0.25);

                let w_cur = omega_d[k] * (1.0 + df_rel);
                let s_cur = sigma_0[k] * (1.0 + dd_rel);
                let p_re = -s_cur;
                let p_im = -w_cur;
                let r_exp = (-s_cur * dt).exp();
                let ang = w_cur * dt;
                let ar = r_exp * ang.cos();
                let ai = -r_exp * ang.sin();
                let denom = p_re * p_re + p_im * p_im;
                let num_re = ar - 1.0;
                let num_im = ai;
                self.a_cur_re[k] = ar;
                self.a_cur_im[k] = ai;
                self.b_cur_re[k] = (num_re * p_re + num_im * p_im) / denom;
                self.b_cur_im[k] = (num_im * p_re - num_re * p_im) / denom;
            }
        }

        // Mechanism D: Orthogonal 2D Givens mode diffusion (gated to zero when silent or choked!)
        if self.diff_amt > 1e-9 && z_rms > 1e-7 && !choked {
            let amp_factor = (z_rms / Self::E_REF).sqrt().min(1.0);
            let angle_scale = self.diff_amt * self.cfg.diffusion_max_angle_rad * amp_factor;
            let offset = (self.quantum_idx & 1) as usize;
            let n_pairs = m.saturating_sub(offset) / 2;

            let (norm_before, energy_before) = (
                z_norm_sq,
                compute_mechanical_energy(z_re, z_im, omega_0, omega_d, sigma_0),
            );

            match self.cfg.givens_mode {
                GivensMode::StandardComplexState => {
                    for p in 0..n_pairs {
                        let ia = offset + 2 * p;
                        let ib = ia + 1;
                        let theta = angle_scale * self.rng_diff.next_normal_f64();
                        let c = theta.cos();
                        let s = theta.sin();
                        let zar = z_re[ia];
                        let zai = z_im[ia];
                        let zbr = z_re[ib];
                        let zbi = z_im[ib];
                        z_re[ia] = c * zar - s * zbr;
                        z_im[ia] = c * zai - s * zbi;
                        z_re[ib] = s * zar + c * zbr;
                        z_im[ib] = s * zai + c * zbi;
                    }
                }
                GivensMode::EnergyCanonical => {
                    // Rotate exact energy-canonical coordinates u_k = q_dot_k + i*omega_{0,k}*q_k
                    // so physical mechanical energy E_a + E_b is conserved identically even at low Q!
                    for p in 0..n_pairs {
                        let ia = offset + 2 * p;
                        let ib = ia + 1;
                        let theta = angle_scale * self.rng_diff.next_normal_f64();
                        let c = theta.cos();
                        let s = theta.sin();

                        let qa = -z_im[ia] / omega_d[ia];
                        let va = z_re[ia] + (sigma_0[ia] / omega_d[ia]) * z_im[ia];
                        let qb = -z_im[ib] / omega_d[ib];
                        let vb = z_re[ib] + (sigma_0[ib] / omega_d[ib]) * z_im[ib];

                        let uar = va;
                        let uai = omega_0[ia] * qa;
                        let ubr = vb;
                        let ubi = omega_0[ib] * qb;

                        let uar_p = c * uar - s * ubr;
                        let uai_p = c * uai - s * ubi;
                        let ubr_p = s * uar + c * ubr;
                        let ubi_p = s * uai + c * ubi;

                        let qa_p = uai_p / omega_0[ia];
                        let va_p = uar_p;
                        let qb_p = ubi_p / omega_0[ib];
                        let vb_p = ubr_p;

                        // Convert back to ZOH state z_k = v_k + (sigma_k - i*omega_d_k) * q_k
                        z_re[ia] = va_p + sigma_0[ia] * qa_p;
                        z_im[ia] = -omega_d[ia] * qa_p;
                        z_re[ib] = vb_p + sigma_0[ib] * qb_p;
                        z_im[ib] = -omega_d[ib] * qb_p;
                    }
                }
            }

            let mut norm_after = 0.0_f64;
            for k in 0..m {
                norm_after += z_re[k] * z_re[k] + z_im[k] * z_im[k];
            }
            let rel_norm_err = (norm_after - norm_before).abs() / norm_before.max(1e-30);
            if rel_norm_err > self.diag.max_givens_rel_norm_err {
                self.diag.max_givens_rel_norm_err = rel_norm_err;
            }
            if energy_before > 1e-30 {
                let energy_after = compute_mechanical_energy(z_re, z_im, omega_0, omega_d, sigma_0);
                let rel_e_err = (energy_after - energy_before).abs() / energy_before;
                if rel_e_err > self.diag.max_givens_rel_energy_err {
                    self.diag.max_givens_rel_energy_err = rel_e_err;
                }
            }
        }

        // Precompute quantum excitation gain for Mechanism A (energy-coupled mode)
        if self.exc_amt > 1e-9 && self.cfg.noise_drive_mode == NoiseDriveMode::EnergyCoupled {
            if choked {
                self.cached_exc_gain = 0.0;
            } else {
                let e_drive = (0.35 * z_rms / Self::E_REF).min(self.cfg.noise_energy_ceiling);
                let g = 1.65 * self.exc_amt * e_drive;
                self.cached_exc_gain = if g > 1e-8 { g } else { 0.0 };
            }
        } else {
            self.cached_exc_gain = 0.0;
        }
    }

    #[inline]
    pub(crate) fn active_poles(&self) -> (&[f64], &[f64], &[f64], &[f64]) {
        (
            &self.a_cur_re,
            &self.a_cur_im,
            &self.b_cur_re,
            &self.b_cur_im,
        )
    }

    /// Advance all per-sample scalar stochastic state (wash envelope, Mechanism A point noise
    /// filters/PRNG, Mechanism E shimmer filter/PRNG, quantum cursor) WITHOUT touching modal state.
    ///
    /// Returns `(drive_gain, point_samples, direct_shimmer_sample)`. The exact same draw order is
    /// used by the reference per-sample path and by the optimized span filler.
    #[inline]
    fn advance_scalar_sample(&mut self, choked: bool) -> (f64, [f64; 4], f64) {
        // Compute current post-strike wash envelope & advance 2-pole exponential state
        let env_val = (self.env_slow - self.env_fast).max(0.0);
        if choked {
            self.env_slow *= self.env_slow_decay * self.env_choke_decay;
            self.env_fast *= self.env_fast_decay * self.env_choke_decay;
        } else {
            self.env_slow *= self.env_slow_decay;
            self.env_fast *= self.env_fast_decay;
        }

        // Mechanism A: always advance point noise streams deterministically
        let mut gain = 0.0_f64;
        let mut pt_samples = [0.0_f64; 4];
        if self.exc_amt > 1e-9 && !self.point_filters.is_empty() {
            gain = match self.cfg.noise_drive_mode {
                NoiseDriveMode::EnergyCoupled => self.cached_exc_gain,
                NoiseDriveMode::FixedEnvelope => {
                    if !choked && env_val > 1e-7 {
                        1.45 * self.exc_amt * env_val
                    } else {
                        0.0
                    }
                }
            };
            for (pt, pf) in self.point_filters.iter_mut().enumerate() {
                let raw = self.rng_exc.next_normal_f64();
                pt_samples[pt] = pf.process(raw) * self.point_scale;
            }
        }

        // Mechanism E: direct band-limited metallic shimmer
        let direct_sample = if let Some(sf) = &mut self.shimmer_filter {
            let raw = self.rng_shim.next_normal_f64();
            let bp = sf.process(raw) * self.shimmer_norm_scale;
            if self.shim_amt > 1e-9 && self.cached_z_hi_rms > 1e-7 && !choked {
                let sh_env = 0.0032
                    * self.shim_amt
                    * (self.cached_z_hi_rms / (0.35 * Self::E_REF)).min(1.5)
                    * (0.08 + 0.92 * env_val).min(1.4);
                sh_env * bp
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Advance quantum cursor
        self.sample_in_quantum += 1;
        if self.sample_in_quantum >= self.quantum_len {
            self.sample_in_quantum = 0;
            self.quantum_idx += 1;
        }

        (gain, pt_samples, direct_sample)
    }

    /// Generate Mechanism A noise excitation force for this sample and add directly into `z`.
    /// Also advances the streaming noise filters deterministically at every sample.
    #[inline]
    pub(crate) fn step_noise_excitation_and_shimmer(
        &mut self,
        choked: bool,
        z_re: &mut [f64],
        z_im: &mut [f64],
    ) -> f64 {
        let (gain, pt_samples, direct_sample) = self.advance_scalar_sample(choked);
        if gain > 1e-12 {
            let n_pts = self.point_filters.len();
            let m = self.mode_count;
            let mut f_sq = 0.0_f64;
            for k in 0..m {
                let mut fk = 0.0_f64;
                for (pt, &pt_s) in pt_samples.iter().enumerate().take(n_pts) {
                    fk += (gain * pt_s) * self.point_drives[pt][k];
                }
                z_re[k] += self.b_cur_re[k] * fk;
                z_im[k] += self.b_cur_im[k] * fk;
                f_sq += fk * fk;
            }
            self.diag.noise_energy_in += f_sq;
        }
        direct_sample
    }

    /// Number of samples remaining before the next fixed control-quantum boundary.
    #[inline]
    pub(crate) fn samples_left_in_quantum(&self) -> usize {
        self.quantum_len - self.sample_in_quantum
    }

    /// `true` when the cursor sits exactly on a control-quantum boundary.
    #[inline]
    pub(crate) fn at_quantum_boundary(&self) -> bool {
        self.sample_in_quantum == 0
    }

    /// Number of Mechanism A drive points that participate in modal excitation.
    #[inline]
    pub(crate) fn active_drive_points(&self) -> usize {
        if self.exc_amt > 1e-9 {
            self.point_filters.len()
        } else {
            0
        }
    }

    /// Mechanism A spatial drive vectors (`P x M_active`).
    #[inline]
    pub(crate) fn point_drives(&self) -> &[Vec<f64>] {
        &self.point_drives
    }

    /// Optimized-backend span filler: advances `len` samples of scalar stochastic state and writes
    /// the per-point modal drive series `series[p * stride + t] = gain_t * point_sample_{p,t}`
    /// (exactly `0.0` when the reference path would skip excitation) plus the direct shimmer
    /// samples. Noise input energy diagnostics use the precomputed drive Gram matrix.
    pub(crate) fn fill_noise_span(
        &mut self,
        choked: bool,
        len: usize,
        stride: usize,
        series: &mut [f64],
        shimmer_out: &mut [f64],
    ) {
        let n_pts = self.active_drive_points();
        for t in 0..len {
            let (gain, pt_s, direct) = self.advance_scalar_sample(choked);
            shimmer_out[t] = direct;
            if gain > 1e-12 {
                let mut sp = [0.0_f64; 4];
                for p in 0..n_pts {
                    sp[p] = gain * pt_s[p];
                    series[p * stride + t] = sp[p];
                }
                let mut f_sq = 0.0_f64;
                for p in 0..n_pts {
                    for q in 0..n_pts {
                        f_sq += sp[p] * sp[q] * self.drive_gram[p * 4 + q];
                    }
                }
                self.diag.noise_energy_in += f_sq;
            } else {
                for p in 0..n_pts {
                    series[p * stride + t] = 0.0;
                }
            }
        }
    }

    /// Runtime stochastic DSP state footprint [bytes].
    pub(crate) fn dsp_state_bytes(&self) -> usize {
        let m = self.mode_count;
        (6 * m + self.point_drives.len() * m) * 8 + m + 512
    }

    pub(crate) fn record_strike_energy(&mut self, e: f64) {
        self.diag.strike_energy_in += e;
    }

    pub(crate) fn record_output_energy(&mut self, modal_scaled: f64, direct_scaled: f64) {
        self.diag.modal_rms_sq_sum += modal_scaled * modal_scaled;
        self.diag.direct_rms_sq_sum += direct_scaled * direct_scaled;
        self.diag.total_samples += 1;
    }

    pub(crate) fn diagnostics(&self) -> StochasticDiagnostics {
        let mut d = self.diag.clone();
        d.finalize_ratios(self.eff_mode_sum, self.eff_mode_samples);
        d
    }

    #[allow(dead_code)]
    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

/// Instantaneous total mechanical energy `sum_k 0.5*(q_dot^2 + omega_0^2*q^2)` of ZOH state.
#[inline]
pub(crate) fn compute_mechanical_energy(
    z_re: &[f64],
    z_im: &[f64],
    omega_0: &[f64],
    omega_d: &[f64],
    sigma: &[f64],
) -> f64 {
    let mut total = 0.0_f64;
    for k in 0..z_re.len() {
        let v = z_re[k] + (sigma[k] / omega_d[k]) * z_im[k];
        let q = -z_im[k] / omega_d[k];
        let w0q = omega_0[k] * q;
        total += 0.5 * (v * v + w0q * w0q);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    #[test]
    fn named_presets_validate_cleanly() {
        for name in &[
            "off",
            "mild",
            "medium",
            "strong",
            "drift-only",
            "givens-only",
            "crash-thin",
            "crash-medium",
        ] {
            let c = StochasticConfig::from_preset_name(name).unwrap();
            c.validate().unwrap();
        }
        assert!(StochasticConfig::from_preset_name("bogus").is_err());
    }

    #[test]
    fn rejects_unsupported_future_features_in_json() {
        let j = parse_json(r#"{"enabled": true, "sizzle": 0.5}"#).unwrap();
        let err = StochasticConfig::from_json(&j).unwrap_err();
        assert!(matches!(err, CymbaliumError::UnsupportedFeature(_)));
    }

    #[test]
    fn rejects_out_of_range_stochastic_parameters() {
        let j = parse_json(r#"{"enabled": true, "randomness": 9.0}"#).unwrap();
        assert!(StochasticConfig::from_json(&j).is_err());

        let j2 = parse_json(r#"{"enabled": true, "noise_num_points": 9}"#).unwrap();
        assert!(StochasticConfig::from_json(&j2).is_err());
    }
}
