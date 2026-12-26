//! Unified Mallet and Wire-Brush Exciter models (CY6c).
//!
//! Faithfully ports `cymbal_lab.exciters` in `f64` scalar precision:
//! - **Mallet**: `SoftFelt`, `MediumFelt`, `HardRubber` presets, supporting BOTH
//!   `MalletMode::Hertz` (bidirectional Hertz + Lankarani–Nikravesh with finite contact-area
//!   spatial averaging) and `MalletMode::SmoothPulse` (lightweight raised-sine bell pulse),
//!   plus deterministic `SplitMix64` alternating L/R Mallet Roll / Cymbal Swell generator.
//! - **Brush**: `Tap`, `Slap`, `Sweep`, `Scrape`, `Swirl` gestures with stochastic bristle
//!   micro-impact trains, fixed-quantum (`control_block_samples = 64`) click-free C0 linear
//!   spatial crossfade, multi-point colored friction noise, and strictly pressure/speed/choke-gated
//!   direct wire-scrape mix. Preserves BOTH CY5.5 Supplement S08 adjusted Ride Jazz Swing
//!   (`BrushParams::ride_v2()`) and CY5.5 X05 legacy settings (`BrushParams::ride_v1()`).

use std::f64::consts::PI;

use crate::error::{CymbaliumError, Result};
use crate::filter::{butter_bandpass_sos, PinkIirFilter, SosFilter, ThreeBandNoiseFilter};
use crate::hertz::HertzStickParams;
use crate::json::JsonValue;
use crate::mode_bank::ModeBank;
use crate::prng::{
    event_uniform_signed, Xoshiro256PlusPlus, DOMAIN_BRUSH_FRICTION, DOMAIN_BRUSH_SCRAPE,
};
use crate::stochastic::NoiseColor;
use crate::strike::StrikeEvent;

#[inline]
fn splitmix64_unit(seed: u64, event_index: u64, param_tag: u64) -> f64 {
    0.5 * (event_uniform_signed(seed, event_index, param_tag) + 1.0)
}

// ===========================================================================
// 1. Mallet Exciter
// ===========================================================================

/// Contact model for Mallet excitation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MalletMode {
    /// Bidirectional Hertz + Lankarani–Nikravesh hysteresis with finite-area spatial averaging.
    Hertz,
    /// Lightweight smooth `sin(pi*u)^2.2` bell pulse with finite-area spatial averaging.
    SmoothPulse,
}

impl MalletMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "hertz" | "bidirectional" => Ok(Self::Hertz),
            "smooth_pulse" | "smooth-pulse" | "pulse" => Ok(Self::SmoothPulse),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown mallet mode '{other}' (expected 'hertz' or 'smooth_pulse')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hertz => "hertz",
            Self::SmoothPulse => "smooth_pulse",
        }
    }
}

/// Physical and empirical parameters for percussion Mallet excitation.
#[derive(Debug, Clone, PartialEq)]
pub struct MalletParams {
    pub name: String,
    pub hardness: f64,
    pub effective_mass_kg: f64,
    pub contact_stiffness_k_h: f64,
    pub contact_time_ms: f64,
    pub contact_loss_restitution: f64,
    pub contact_area_radius_norm: f64,
    pub contact_area_points: usize,
    pub max_impact_velocity_m_s: f64,
    pub velocity_exponent: f64,
    pub mode: MalletMode,
    pub substeps: usize,
    pub max_contact_window_ms: f64,
    pub clearance_m: f64,
}

impl MalletParams {
    pub fn soft_felt(mode: MalletMode) -> Self {
        Self {
            name: "soft_felt".into(),
            hardness: 0.12,
            effective_mass_kg: 0.032,
            contact_stiffness_k_h: 8.5e5,
            contact_time_ms: 3.3,
            contact_loss_restitution: 0.40,
            contact_area_radius_norm: 0.068,
            contact_area_points: 5,
            max_impact_velocity_m_s: 4.5,
            velocity_exponent: 1.15,
            mode,
            substeps: 4,
            max_contact_window_ms: 28.0,
            clearance_m: 2.0e-4,
        }
    }

    pub fn medium_felt(mode: MalletMode) -> Self {
        Self {
            name: "medium_felt".into(),
            hardness: 0.32,
            effective_mass_kg: 0.025,
            contact_stiffness_k_h: 3.2e6,
            contact_time_ms: 2.0,
            contact_loss_restitution: 0.52,
            contact_area_radius_norm: 0.044,
            contact_area_points: 5,
            max_impact_velocity_m_s: 4.8,
            velocity_exponent: 1.15,
            mode,
            substeps: 4,
            max_contact_window_ms: 28.0,
            clearance_m: 2.0e-4,
        }
    }

    pub fn hard_rubber(mode: MalletMode) -> Self {
        Self {
            name: "hard_rubber".into(),
            hardness: 0.66,
            effective_mass_kg: 0.020,
            contact_stiffness_k_h: 1.5e7,
            contact_time_ms: 1.05,
            contact_loss_restitution: 0.68,
            contact_area_radius_norm: 0.024,
            contact_area_points: 5,
            max_impact_velocity_m_s: 5.2,
            velocity_exponent: 1.15,
            mode,
            substeps: 4,
            max_contact_window_ms: 28.0,
            clearance_m: 2.0e-4,
        }
    }

    pub fn from_preset_name(name: &str, mode: MalletMode) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "soft_felt" | "soft-felt" | "soft" => Ok(Self::soft_felt(mode)),
            "medium_felt" | "medium-felt" | "medium" => Ok(Self::medium_felt(mode)),
            "hard_rubber" | "hard-rubber" | "hard" => Ok(Self::hard_rubber(mode)),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown mallet preset '{other}' (expected soft_felt, medium_felt, or hard_rubber)"
            ))),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.hardness.is_finite() || !(0.0..=1.0).contains(&self.hardness) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "mallet.hardness must be in [0, 1], got {}",
                self.hardness
            )));
        }
        if !self.effective_mass_kg.is_finite() || !(1e-3..=1.0).contains(&self.effective_mass_kg) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "mallet.effective_mass_kg must be in [1e-3, 1.0], got {}",
                self.effective_mass_kg
            )));
        }
        if !self.contact_stiffness_k_h.is_finite() || self.contact_stiffness_k_h <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "mallet.contact_stiffness_k_h must be finite and > 0".into(),
            ));
        }
        if !self.contact_time_ms.is_finite() || !(0.1..=50.0).contains(&self.contact_time_ms) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "mallet.contact_time_ms must be in [0.1, 50.0], got {}",
                self.contact_time_ms
            )));
        }
        if !self.contact_loss_restitution.is_finite()
            || !(0.01..=1.0).contains(&self.contact_loss_restitution)
        {
            return Err(CymbaliumError::InvalidParameter(
                "mallet.contact_loss_restitution must be in [0.01, 1.0]".into(),
            ));
        }
        if !self.contact_area_radius_norm.is_finite()
            || !(0.0..=0.35).contains(&self.contact_area_radius_norm)
        {
            return Err(CymbaliumError::InvalidParameter(
                "mallet.contact_area_radius_norm must be in [0.0, 0.35]".into(),
            ));
        }
        if !(1..=9).contains(&self.contact_area_points) {
            return Err(CymbaliumError::InvalidParameter(
                "mallet.contact_area_points must be in 1..=9".into(),
            ));
        }
        if !(1..=32).contains(&self.substeps) {
            return Err(CymbaliumError::InvalidParameter(
                "mallet.substeps must be in 1..=32".into(),
            ));
        }
        Ok(())
    }

    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        if obj.as_object().is_none() {
            return Err(CymbaliumError::Json(
                "mallet config must be a JSON object".into(),
            ));
        }
        let mode = match obj.opt_str("mode")? {
            Some(m) => MalletMode::parse(m)?,
            None => MalletMode::Hertz,
        };
        let mut p = match obj.opt_str("preset")?.or(obj.opt_str("name")?) {
            Some(name) => Self::from_preset_name(name, mode)?,
            None => Self::soft_felt(mode),
        };
        if let Some(v) = obj.opt_f64("hardness")? {
            p.hardness = v;
        }
        if let Some(v) = obj.opt_f64("effective_mass_kg")? {
            p.effective_mass_kg = v;
        }
        if let Some(v) = obj.opt_f64("contact_stiffness_k_h")? {
            p.contact_stiffness_k_h = v;
        }
        if let Some(v) = obj.opt_f64("contact_time_ms")? {
            p.contact_time_ms = v;
        }
        if let Some(v) = obj.opt_f64("contact_loss_restitution")? {
            p.contact_loss_restitution = v;
        }
        if let Some(v) = obj.opt_f64("contact_area_radius_norm")? {
            p.contact_area_radius_norm = v;
        }
        if let Some(v) = obj.opt_u64("contact_area_points")? {
            p.contact_area_points = v as usize;
        }
        if let Some(v) = obj.opt_f64("max_impact_velocity_m_s")? {
            p.max_impact_velocity_m_s = v;
        }
        if let Some(v) = obj.opt_f64("velocity_exponent")? {
            p.velocity_exponent = v;
        }
        if let Some(v) = obj.opt_u64("substeps")? {
            p.substeps = v as usize;
        }
        if let Some(v) = obj.opt_f64("max_contact_window_ms")? {
            p.max_contact_window_ms = v;
        }
        if let Some(v) = obj.opt_f64("clearance_m")? {
            p.clearance_m = v;
        }
        p.validate()?;
        Ok(p)
    }

    /// Convert to effective `HertzStickParams` for a specific event's `stick_hardness` so
    /// `ActiveHertzContact` runs the exact mallet stiffness & mass directly inside `CymbalEngine`!
    pub fn to_effective_hertz_params(&self, event_hardness: f64) -> HertzStickParams {
        let k_eff = self.contact_stiffness_k_h * (0.75 + 0.5 * event_hardness.clamp(0.0, 1.0));
        // Invert stick_stiffness_for_hardness(h, base) = base * 10^(-1.1 + 1.75*h)
        let h_clamped = event_hardness.clamp(0.0, 1.0);
        let base_equiv = k_eff / 10.0_f64.powf(-1.1 + 1.75 * h_clamped);
        HertzStickParams {
            stick_mass_kg: self.effective_mass_kg,
            contact_stiffness_base: base_equiv,
            restitution_coeff: self.contact_loss_restitution,
            max_impact_velocity_m_s: self.max_impact_velocity_m_s,
            velocity_exponent: self.velocity_exponent,
            substeps: self.substeps,
            max_contact_window_ms: self.max_contact_window_ms,
            clearance_m: self.clearance_m,
        }
    }
}

/// Spatially averaged modal response over a finite mallet contact patch.
///
/// Exact match with Python `cymbal_lab.exciters._mallet_patch_spatial_response`.
pub fn mallet_patch_spatial_response(
    bank: &ModeBank,
    radius_norm: f64,
    angle_rad: f64,
    area_radius_norm: f64,
    num_points: usize,
) -> Vec<f64> {
    if area_radius_norm <= 1e-4 || num_points <= 1 {
        return bank.spatial_response(radius_norm, angle_rad);
    }

    let dr = area_radius_norm;
    let r_safe = radius_norm.max(0.16);
    let dth = dr / r_safe;

    let offsets_5: [(f64, f64, f64); 5] = [
        (0.0, 0.0, 0.40),
        (dr * 0.72, 0.0, 0.15),
        (-dr * 0.72, 0.0, 0.15),
        (0.0, dth * 0.72, 0.15),
        (0.0, -dth * 0.72, 0.15),
    ];
    let offsets_9: [(f64, f64, f64); 9] = [
        (0.0, 0.0, 0.28),
        (dr * 0.7, 0.0, 0.10),
        (-dr * 0.7, 0.0, 0.10),
        (0.0, dth * 0.7, 0.10),
        (0.0, -dth * 0.7, 0.10),
        (dr * 0.5, dth * 0.5, 0.08),
        (dr * 0.5, -dth * 0.5, 0.08),
        (-dr * 0.5, dth * 0.5, 0.08),
        (-dr * 0.5, -dth * 0.5, 0.08),
    ];

    let slice: &[(f64, f64, f64)] = if num_points >= 9 {
        &offsets_9
    } else {
        &offsets_5[..num_points.clamp(1, 5)]
    };

    let m = bank.mode_count();
    let mut acc = vec![0.0_f64; m];
    let mut w_sum = 0.0_f64;
    for &(ro, tho, wt) in slice {
        let rc = (radius_norm + ro).clamp(0.06, 0.99);
        let sp = bank.spatial_response(rc, angle_rad + tho);
        for k in 0..m {
            acc[k] += wt * sp[k];
        }
        w_sum += wt;
    }
    let inv_w = 1.0 / w_sum.max(1e-12);
    for v in &mut acc {
        *v *= inv_w;
    }
    acc
}

/// Generate smooth raised-sine mallet force pulse (in audio force units `f_n / ref_imp`).
///
/// Exact match with Python `cymbal_lab.exciters.render_mallet_cymbal` (`mode == "smooth_pulse"`).
pub fn generate_mallet_smooth_pulse(
    velocity: f64,
    mp: &MalletParams,
    sample_rate: u32,
    ref_impulse_scale: f64,
) -> Vec<f64> {
    if velocity <= 0.0 {
        return Vec::new();
    }
    let sr = sample_rate as f64;
    let dt = 1.0 / sr;
    let v_clamped = velocity.clamp(0.03, 1.0);
    let tc_s = (mp.contact_time_ms * 1e-3) * v_clamped.powf(-0.18);
    let n_p = ((tc_s * sr).round_ties_even() as usize).max(6);
    let v0 = mp.max_impact_velocity_m_s * v_clamped.powf(mp.velocity_exponent);
    let target_imp = mp.effective_mass_kg * v0 * (1.0 + mp.contact_loss_restitution) * 0.62;

    let mut shape = Vec::with_capacity(n_p);
    let mut sum = 0.0_f64;
    for i in 0..n_p {
        let u = (i as f64) / ((n_p - 1).max(1) as f64);
        let val = (PI * u).sin().max(0.0).powf(2.2);
        shape.push(val);
        sum += val;
    }
    let area = (sum * dt).max(1e-12);
    let scale = (target_imp / area) / ref_impulse_scale.max(1e-12);
    for v in &mut shape {
        *v *= scale;
    }
    shape
}

/// Generate deterministic alternating L/R Mallet Roll / Cymbal Swell events.
///
/// Exact match with Python `cymbal_lab.exciters.generate_mallet_roll_events` (`SplitMix64`).
#[allow(clippy::too_many_arguments)]
pub fn generate_mallet_roll_events(
    start_s: f64,
    roll_duration_s: f64,
    peak_time_frac: f64,
    hits_per_sec: f64,
    min_velocity: f64,
    peak_velocity: f64,
    end_velocity: f64,
    radius_norm: f64,
    mallet_hardness: f64,
    seed: u64,
) -> Vec<StrikeEvent> {
    let n_hits = ((roll_duration_s * hits_per_sec).round_ties_even() as usize).max(4);
    let dt_hit = roll_duration_s / (n_hits as f64);
    let mut events = Vec::with_capacity(n_hits);

    for k in 0..n_hits {
        let u = (k as f64) / ((n_hits - 1).max(1) as f64);
        let vel = if u <= peak_time_frac {
            let env = (u / peak_time_frac.max(1e-6)).powf(1.45);
            min_velocity + (peak_velocity - min_velocity) * env
        } else {
            let env = (1.0 - (u - peak_time_frac) / (1.0 - peak_time_frac).max(1e-6)).powf(1.25);
            end_velocity + (peak_velocity - end_velocity) * env
        };

        let kk = k as u64;
        let jt = (splitmix64_unit(seed, kk, 1) - 0.5) * 0.008;
        let jr = (splitmix64_unit(seed, kk, 2) - 0.5) * 0.04;
        let jth = (splitmix64_unit(seed, kk, 3) - 0.5) * 0.22;
        let jv = 1.0 + (splitmix64_unit(seed, kk, 4) - 0.5) * 0.12;

        let base_angle = if k % 2 == 0 { 0.45 } else { PI - 0.45 };
        let t_k = (start_s + (k as f64) * dt_hit + jt).max(0.005);
        let r_k = (radius_norm + jr).clamp(0.50, 0.96);
        let v_k = (vel * jv).clamp(0.05, 1.0);
        let zone = if r_k >= 0.82 { "edge" } else { "bow" };
        if let Ok(ev) = StrikeEvent::new(
            t_k,
            r_k,
            base_angle + jth,
            v_k,
            mallet_hardness.clamp(0.0, 1.0),
            Some(zone.into()),
        ) {
            events.push(ev);
        }
    }
    events.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    events
}

// ===========================================================================
// 2. Wire-Brush Exciter (Tap, Slap, Sweep, Scrape, Swirl)
// ===========================================================================

/// Brush playing technique.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushGestureKind {
    Tap,
    Slap,
    Sweep,
    Scrape,
    Swirl,
}

impl BrushGestureKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "tap" => Ok(Self::Tap),
            "slap" => Ok(Self::Slap),
            "sweep" => Ok(Self::Sweep),
            "scrape" => Ok(Self::Scrape),
            "swirl" => Ok(Self::Swirl),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown brush gesture kind '{other}' (expected tap, slap, sweep, scrape, swirl)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tap => "tap",
            Self::Slap => "slap",
            Self::Sweep => "sweep",
            Self::Scrape => "scrape",
            Self::Swirl => "swirl",
        }
    }
}

/// Parameters for Wire-Brush excitation.
#[derive(Debug, Clone, PartialEq)]
pub struct BrushParams {
    pub brush_density: f64,
    pub wire_stiffness: f64,
    pub pressure: f64,
    pub sweep_speed: f64,
    pub contact_spread_norm: f64,
    pub noise_color: NoiseColor,
    pub direct_scrape_mix: f64,
    pub num_fan_points: usize,
    pub control_block_samples: usize,
    pub seed: u64,
}

impl BrushParams {
    /// CY5.5 Supplement S08 adjusted Ride Jazz Swing setting (rated "良い").
    pub fn ride_v2() -> Self {
        Self {
            brush_density: 0.88,
            wire_stiffness: 0.40,
            pressure: 0.66,
            sweep_speed: 0.58,
            contact_spread_norm: 0.13,
            noise_color: NoiseColor::BandLimited,
            direct_scrape_mix: 0.30,
            num_fan_points: 4,
            control_block_samples: 64,
            seed: 5590,
        }
    }

    /// CY5.5 X05 legacy Ride Brush setting (preserved for comparison).
    pub fn ride_v1() -> Self {
        Self {
            brush_density: 0.72,
            wire_stiffness: 0.52,
            pressure: 0.55,
            sweep_speed: 0.55,
            contact_spread_norm: 0.10,
            noise_color: NoiseColor::BandLimited,
            direct_scrape_mix: 0.22,
            num_fan_points: 4,
            control_block_samples: 64,
            seed: 5530,
        }
    }

    /// CY5.5 X08 Hi-Hat Brush Groove setting (rated "良い").
    pub fn hihat_default() -> Self {
        Self {
            brush_density: 0.78,
            wire_stiffness: 0.58,
            pressure: 0.58,
            sweep_speed: 0.55,
            contact_spread_norm: 0.10,
            noise_color: NoiseColor::BandLimited,
            direct_scrape_mix: 0.25,
            num_fan_points: 4,
            control_block_samples: 64,
            seed: 5530,
        }
    }

    pub fn from_preset_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "ride_v2" | "ride-v2" | "jazz_ride" | "default" => Ok(Self::ride_v2()),
            "ride_v1" | "ride-v1" | "legacy" => Ok(Self::ride_v1()),
            "hihat" | "hi-hat" => Ok(Self::hihat_default()),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown brush preset '{other}' (expected ride_v2, ride_v1, hihat)"
            ))),
        }
    }

    pub fn validate(&self) -> Result<()> {
        let chk = |n: &str, v: f64, lo: f64, hi: f64| -> Result<()> {
            if !v.is_finite() || !(lo..=hi).contains(&v) {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "brush.{n} must be in [{lo}, {hi}], got {v}"
                )));
            }
            Ok(())
        };
        chk("brush_density", self.brush_density, 0.0, 1.5)?;
        chk("wire_stiffness", self.wire_stiffness, 0.0, 1.0)?;
        chk("pressure", self.pressure, 0.0, 1.5)?;
        chk("sweep_speed", self.sweep_speed, 0.0, 1.5)?;
        chk("contact_spread_norm", self.contact_spread_norm, 0.01, 0.25)?;
        chk("direct_scrape_mix", self.direct_scrape_mix, 0.0, 1.5)?;
        if !(1..=6).contains(&self.num_fan_points) {
            return Err(CymbaliumError::InvalidParameter(
                "brush.num_fan_points must be in 1..=6".into(),
            ));
        }
        if !(16..=512).contains(&self.control_block_samples) {
            return Err(CymbaliumError::InvalidParameter(
                "brush.control_block_samples must be in 16..=512".into(),
            ));
        }
        Ok(())
    }

    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        if obj.as_object().is_none() {
            return Err(CymbaliumError::Json(
                "brush config must be a JSON object".into(),
            ));
        }
        let mut p = match obj.opt_str("preset")? {
            Some(name) => Self::from_preset_name(name)?,
            None => Self::ride_v2(),
        };
        if let Some(v) = obj.opt_f64("brush_density")? {
            p.brush_density = v;
        }
        if let Some(v) = obj.opt_f64("wire_stiffness")? {
            p.wire_stiffness = v;
        }
        if let Some(v) = obj.opt_f64("pressure")? {
            p.pressure = v;
        }
        if let Some(v) = obj.opt_f64("sweep_speed")? {
            p.sweep_speed = v;
        }
        if let Some(v) = obj.opt_f64("contact_spread_norm")? {
            p.contact_spread_norm = v;
        }
        if let Some(s) = obj.opt_str("noise_color")? {
            p.noise_color = NoiseColor::parse(s)?;
        }
        if let Some(v) = obj.opt_f64("direct_scrape_mix")? {
            p.direct_scrape_mix = v;
        }
        if let Some(v) = obj.opt_u64("num_fan_points")? {
            p.num_fan_points = v as usize;
        }
        if let Some(v) = obj.opt_u64("control_block_samples")? {
            p.control_block_samples = v as usize;
        }
        if let Some(v) = obj.opt_u64("seed")? {
            p.seed = v;
        }
        p.validate()?;
        Ok(p)
    }
}

impl Default for BrushParams {
    fn default() -> Self {
        Self::ride_v2()
    }
}

/// A single wire-brush gesture (discrete Tap/Slap or continuous Sweep/Scrape/Swirl).
#[derive(Debug, Clone, PartialEq)]
pub struct BrushGesture {
    pub kind: BrushGestureKind,
    pub start_s: f64,
    pub duration_s: f64,
    pub r_start: f64,
    pub theta_start: f64,
    pub r_end: f64,
    pub theta_end: f64,
    pub velocity: f64,
    pub pressure: f64,
    pub sweep_speed: f64,
    pub fade_s: f64,
}

impl BrushGesture {
    pub fn validate(&self) -> Result<()> {
        if !self.start_s.is_finite() || self.start_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture start_s must be finite and >= 0".into(),
            ));
        }
        if !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture duration_s must be finite and > 0".into(),
            ));
        }
        if !self.r_start.is_finite()
            || !(0.0..=1.0).contains(&self.r_start)
            || !self.r_end.is_finite()
            || !(0.0..=1.0).contains(&self.r_end)
        {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture r_start/r_end must be in [0, 1]".into(),
            ));
        }
        if !self.theta_start.is_finite() || !self.theta_end.is_finite() {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture theta must be finite".into(),
            ));
        }
        if !self.velocity.is_finite() || !(0.0..=1.0).contains(&self.velocity) {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture velocity must be in [0, 1]".into(),
            ));
        }
        if !self.pressure.is_finite() || !(0.0..=1.0).contains(&self.pressure) {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture pressure must be in [0, 1]".into(),
            ));
        }
        if !self.sweep_speed.is_finite() || !(0.0..=1.5).contains(&self.sweep_speed) {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture sweep_speed must be in [0, 1.5]".into(),
            ));
        }
        if !self.fade_s.is_finite() || self.fade_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "brush gesture fade_s must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }

    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        let kind_str = obj
            .opt_str("gesture")?
            .or(obj.opt_str("kind")?)
            .unwrap_or("tap");
        let kind = BrushGestureKind::parse(kind_str)?;
        let start_s = match obj.opt_f64("start_s")? {
            Some(t) => t,
            None => obj.req_f64("time_s")?,
        };
        let duration_s = obj.opt_f64("duration_s")?.unwrap_or(match kind {
            BrushGestureKind::Tap => 0.025,
            BrushGestureKind::Slap => 0.035,
            _ => 0.35,
        });
        let r_start = obj
            .opt_f64("r_start")?
            .or(obj.opt_f64("radius_norm")?)
            .unwrap_or(0.66);
        let theta_start = obj
            .opt_f64("theta_start")?
            .or(obj.opt_f64("angle_rad")?)
            .unwrap_or(0.2);
        let r_end = obj.opt_f64("r_end")?.unwrap_or(0.84);
        let theta_end = obj.opt_f64("theta_end")?.unwrap_or(theta_start + 1.2);
        let velocity = obj.opt_f64("velocity")?.unwrap_or(0.70);
        let pressure = obj.opt_f64("pressure")?.unwrap_or(0.60);
        let sweep_speed = obj.opt_f64("sweep_speed")?.unwrap_or(0.55);
        let fade_s = obj.opt_f64("fade_s")?.unwrap_or(0.025);

        let g = Self {
            kind,
            start_s,
            duration_s,
            r_start,
            theta_start,
            r_end,
            theta_end,
            velocity,
            pressure,
            sweep_speed,
            fade_s,
        };
        g.validate()?;
        Ok(g)
    }
}

/// Evaluate `(active_env, r_center, theta_center, speed_eff)` at time `t` (C1 smooth ramps).
///
/// Enforces exact silence (`active_env == 0.0`) when `pressure == 0` OR (for continuous
/// `Sweep`/`Scrape`/`Swirl`) when `sweep_speed == 0`!
pub fn eval_brush_gesture_state(
    g: &BrushGesture,
    t: f64,
    bp: &BrushParams,
) -> (f64, f64, f64, f64) {
    if t < g.start_s || t > g.start_s + g.duration_s {
        return (0.0, g.r_start, g.theta_start, 0.0);
    }
    let dur = g.duration_s.max(1e-4);
    let u = ((t - g.start_s) / dur).clamp(0.0, 1.0);
    let p_eff = (g.pressure * bp.pressure * 1.65).clamp(0.0, 1.0);
    if p_eff <= 1e-6 || g.velocity <= 1e-6 {
        return (0.0, g.r_start, g.theta_start, 0.0);
    }

    if matches!(g.kind, BrushGestureKind::Tap | BrushGestureKind::Slap) {
        let env = (PI * u).sin().max(0.0).powf(1.4);
        return (
            env * p_eff * g.velocity,
            g.r_start,
            g.theta_start,
            0.35 + 0.45 * g.velocity,
        );
    }

    // Continuous gestures require non-zero tangential motion!
    if g.sweep_speed * bp.sweep_speed <= 1e-6 {
        return (0.0, g.r_start, g.theta_start, 0.0);
    }

    let fade_u = (g.fade_s.max(0.012) / dur).min(0.42);
    let env = if u < fade_u {
        0.5 * (1.0 - (PI * u / fade_u).cos())
    } else if u > 1.0 - fade_u {
        0.5 * (1.0 - (PI * (1.0 - u) / fade_u).cos())
    } else {
        1.0
    };

    if g.kind == BrushGestureKind::Swirl {
        let r_mid = 0.5 * (g.r_start + g.r_end);
        let r_amp = (0.5 * (g.r_end - g.r_start).abs()).max(0.06);
        let n_turns = (dur * (0.9 + 1.1 * g.sweep_speed)).max(0.75);
        let phi = 2.0 * PI * n_turns * u;
        let r_c = (r_mid + r_amp * phi.cos()).clamp(0.28, 0.94);
        let th_c = g.theta_start + phi;
        let spd = (g.sweep_speed * bp.sweep_speed * 1.5 * (0.78 + 0.22 * phi.sin().abs()))
            .clamp(0.05, 1.0);
        return (env * p_eff * g.velocity, r_c, th_c, spd);
    }

    let s_u = 0.5 * (1.0 - (PI * u).cos());
    let r_c = (g.r_start + (g.r_end - g.r_start) * s_u).clamp(0.24, 0.96);
    let th_c = g.theta_start + (g.theta_end - g.theta_start) * s_u;
    let spd_mod = 0.45 + 0.55 * (PI * u).sin();
    let spd = (g.sweep_speed * bp.sweep_speed * 1.6 * spd_mod).clamp(0.05, 1.0);
    (env * p_eff * g.velocity, r_c, th_c, spd)
}

/// A single generated stochastic bristle micro-impact pulse.
#[derive(Debug, Clone)]
pub struct BrushMicroImpact {
    pub start_sample: u64,
    pub pulse: Vec<f64>,
    pub radius_norm: f64,
    pub angle_rad: f64,
}

/// Deterministically expand brush gestures into bristle micro-impact pulse trains.
///
/// Exact match with Python `cymbal_lab.exciters._build_brush_micro_impacts` (`SplitMix64`).
pub fn build_brush_micro_impacts(
    gestures: &[BrushGesture],
    bp: &BrushParams,
    sample_rate: u32,
) -> Vec<BrushMicroImpact> {
    let mut impacts = Vec::new();
    if bp.pressure <= 1e-6 || bp.brush_density <= 1e-6 {
        return impacts;
    }
    let sr = sample_rate as f64;
    let stiff = bp.wire_stiffness.clamp(0.0, 1.0);
    let dens = bp.brush_density.clamp(0.0, 1.0);
    let spread = bp.contact_spread_norm.clamp(0.02, 0.20);

    for (g_idx, g) in gestures.iter().enumerate() {
        if g.pressure <= 1e-6 || g.velocity <= 1e-6 {
            continue;
        }
        let gi = g_idx as u64;
        if matches!(g.kind, BrushGestureKind::Tap | BrushGestureKind::Slap) {
            let is_tap = g.kind == BrushGestureKind::Tap;
            let n_wires = (if is_tap {
                5.0 + 7.0 * dens
            } else {
                9.0 + 10.0 * dens
            })
            .round_ties_even() as usize;
            let span_s = if is_tap { 0.0042 } else { 0.0085 };
            let base_amp = (if is_tap { 18.0 } else { 28.0 })
                * g.velocity.powf(1.25)
                * (g.pressure * bp.pressure).max(0.05).sqrt();
            let norm_w = 1.0 / (n_wires.max(1) as f64).sqrt();

            for w_k in 0..n_wires {
                let key = gi * 1000 + (w_k as u64);
                let u_t = splitmix64_unit(bp.seed, key, 11);
                let u_r = (splitmix64_unit(bp.seed, key, 12) - 0.5) * 2.0;
                let u_th = (splitmix64_unit(bp.seed, key, 13) - 0.5) * 2.0;
                let u_a = 0.55 + 0.90 * splitmix64_unit(bp.seed, key, 14);
                let t_hit = g.start_s + span_s * u_t.powf(1.35);
                if t_hit < 0.0 {
                    continue;
                }
                let s0 = (t_hit * sr).round_ties_even() as u64;
                let tc_s =
                    (0.00080 - 0.00048 * stiff) * (0.8 + 0.4 * splitmix64_unit(bp.seed, key, 15));
                let n_p = ((tc_s * sr).round_ties_even() as usize).max(4);
                let mut pulse = Vec::with_capacity(n_p);
                for i in 0..n_p {
                    let tp = (i as f64) / ((n_p - 1).max(1) as f64);
                    pulse.push((PI * tp).sin().max(0.0).powf(1.6) * (base_amp * norm_w * u_a));
                }
                let r_w = (g.r_start + u_r * spread * 0.65).clamp(0.14, 0.97);
                let th_w = g.theta_start + u_th * (spread / r_w.max(0.25));
                impacts.push(BrushMicroImpact {
                    start_sample: s0,
                    pulse,
                    radius_norm: r_w,
                    angle_rad: th_w,
                });
            }

            if g.kind == BrushGestureKind::Slap {
                let s0 = (g.start_s * sr).round_ties_even() as u64;
                let n_b = ((0.0032 * sr).round_ties_even() as usize).max(12);
                let amp = 14.0 * g.velocity * (g.pressure * bp.pressure).sqrt();
                let mut pulse = Vec::with_capacity(n_b);
                for i in 0..n_b {
                    let tp = (i as f64) / ((n_b - 1).max(1) as f64);
                    pulse.push((PI * tp).sin().max(0.0).powi(2) * amp);
                }
                impacts.push(BrushMicroImpact {
                    start_sample: s0,
                    pulse,
                    radius_norm: g.r_start,
                    angle_rad: g.theta_start,
                });
            }
        } else {
            if g.sweep_speed * bp.sweep_speed <= 1e-6 {
                continue;
            }
            let mut rate_hz = (35.0 + 115.0 * dens) * (0.4 + 0.8 * g.sweep_speed * bp.sweep_speed);
            if g.kind == BrushGestureKind::Scrape {
                rate_hz *= 1.35;
            }
            let n_catches = ((g.duration_s * rate_hz).round_ties_even() as usize).max(3);
            let catch_scale = (if g.kind == BrushGestureKind::Scrape {
                14.0
            } else {
                9.5
            }) * (0.45 + 0.55 * stiff)
                / (rate_hz / 60.0).max(1.0).sqrt();

            for c_k in 0..n_catches {
                let key = gi * 10_000 + (c_k as u64);
                let u_t = splitmix64_unit(bp.seed, key, 21);
                let t_c = g.start_s + u_t * g.duration_s;
                let (env_c, r_c, th_c, spd_c) = eval_brush_gesture_state(g, t_c, bp);
                if env_c <= 1e-4 {
                    continue;
                }
                let s0 = (t_c * sr).round_ties_even() as u64;
                let u_r = (splitmix64_unit(bp.seed, key, 22) - 0.5) * 2.0;
                let u_th = (splitmix64_unit(bp.seed, key, 23) - 0.5) * 2.0;
                let u_a = 0.40 + 1.20 * splitmix64_unit(bp.seed, key, 24);
                let tc_s = 0.00045 - 0.00022 * stiff;
                let n_p = ((tc_s * sr).round_ties_even() as usize).max(4);
                let amp = catch_scale * env_c * (0.4 + 0.8 * spd_c) * u_a;
                let mut pulse = Vec::with_capacity(n_p);
                for i in 0..n_p {
                    let tp = (i as f64) / ((n_p - 1).max(1) as f64);
                    pulse.push((PI * tp).sin().max(0.0).powf(1.5) * amp);
                }
                let r_w = (r_c + u_r * spread * 0.7).clamp(0.20, 0.97);
                let th_w = th_c + u_th * (spread / r_w.max(0.25));
                impacts.push(BrushMicroImpact {
                    start_sample: s0,
                    pulse,
                    radius_norm: r_w,
                    angle_rad: th_w,
                });
            }
        }
    }
    impacts
}

#[derive(Debug, Clone)]
enum BrushFanNoise {
    White,
    Pink(PinkIirFilter),
    BandLimited(ThreeBandNoiseFilter),
}

impl BrushFanNoise {
    fn new(color: NoiseColor, sr: f64, gains: [f64; 3]) -> Result<Self> {
        match color {
            NoiseColor::White => Ok(Self::White),
            NoiseColor::Pink => Ok(Self::Pink(PinkIirFilter::new())),
            NoiseColor::BandLimited => Ok(Self::BandLimited(ThreeBandNoiseFilter::new(sr, gains)?)),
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

/// Summary diagnostics emitted by Brush excitation.
#[derive(Debug, Clone, Default)]
pub struct BrushDiagnostics {
    pub num_gestures: usize,
    pub num_micro_impacts: usize,
    pub direct_scrape_rms_ratio: f64,
}

/// Streaming fixed-quantum (`control_block_samples = 64`) Brush friction & direct scrape runtime.
///
/// Click-free C0 linear interpolation of moving fan spatial vectors `D_prev -> D_next`.
/// Strictly block-size invariant!
#[derive(Debug, Clone)]
pub(crate) struct BrushStreamingRuntime {
    params: BrushParams,
    sample_rate: u32,
    dt: f64,
    mode_count: usize,
    is_hihat: bool,

    quantum_len: usize,
    sample_in_quantum: usize,

    rng_fric: Xoshiro256PlusPlus,
    rng_scrape: Xoshiro256PlusPlus,
    fan_filters: Vec<BrushFanNoise>,
    fan_scale: f64,
    fan_r_off: Vec<f64>,
    fan_th_off: Vec<f64>,
    scrape_filter: SosFilter,
    scrape_norm_scale: f64,

    // C0 crossfade state across current internal quantum
    env_prev: f64,
    dir_prev: f64,
    d_prev: Option<Vec<Vec<f64>>>,
    env_next: f64,
    dir_next: f64,
    d_next: Option<Vec<Vec<f64>>>,
    choke_direct_env: f64,
    choke_direct_mult: f64,
    friction_force_scale: f64,
    direct_gain_scale: f64,
}

impl BrushStreamingRuntime {
    pub(crate) fn new(
        params: BrushParams,
        sample_rate: u32,
        mode_count: usize,
        is_hihat: bool,
    ) -> Result<Self> {
        params.validate()?;
        let sr = sample_rate as f64;
        let dt = 1.0 / sr;
        let nyq = 0.5 * sr;
        let n_fan = if is_hihat {
            params.num_fan_points.clamp(1, 4)
        } else {
            params.num_fan_points.clamp(1, 6)
        };
        let stiff = params.wire_stiffness.clamp(0.0, 1.0);
        let band_gains = if is_hihat {
            [0.08, 0.50, 0.85 + 0.55 * stiff]
        } else {
            [0.12 * (1.0 - 0.5 * stiff), 0.55, 0.70 + 0.60 * stiff]
        };

        let mut fan_filters = Vec::with_capacity(n_fan);
        for _ in 0..n_fan {
            fan_filters.push(BrushFanNoise::new(params.noise_color, sr, band_gains)?);
        }

        let (f_lo_sc, f_hi_sc) = if is_hihat {
            (3400.0, 16_500.0_f64.min(nyq * 0.92))
        } else {
            (
                2600.0 + 1800.0 * stiff,
                (14_500.0 + 3000.0 * stiff).min(nyq * 0.92),
            )
        };
        let scrape_filter = butter_bandpass_sos(3, f_lo_sc, f_hi_sc, sr)?;
        let scrape_norm_scale = 1.0 / scrape_filter.white_noise_rms_gain(4096);

        let spread = if is_hihat {
            params.contact_spread_norm.clamp(0.02, 0.16)
        } else {
            params.contact_spread_norm.clamp(0.02, 0.20)
        };
        let mut fan_r_off = Vec::with_capacity(n_fan);
        let mut fan_th_off = Vec::with_capacity(n_fan);
        let r_span = if is_hihat { 0.6 * spread } else { 0.7 * spread };
        let th_span = if is_hihat { 0.7 * spread } else { 0.8 * spread };
        for i in 0..n_fan {
            let u = if n_fan > 1 {
                -1.0 + 2.0 * (i as f64) / ((n_fan - 1) as f64)
            } else {
                0.0
            };
            fan_r_off.push(u * r_span);
            fan_th_off.push(u * th_span);
        }

        let friction_force_scale =
            (if is_hihat { 9.5 } else { 8.5 }) * (0.55 + 0.60 * params.brush_density);
        let direct_gain_scale = if is_hihat { 0.0032 } else { 0.0022 };

        Ok(Self {
            quantum_len: params.control_block_samples.max(16),
            rng_fric: Xoshiro256PlusPlus::from_seed_and_domain(params.seed, DOMAIN_BRUSH_FRICTION),
            rng_scrape: Xoshiro256PlusPlus::from_seed_and_domain(params.seed, DOMAIN_BRUSH_SCRAPE),
            params,
            sample_rate,
            dt,
            mode_count,
            is_hihat,
            sample_in_quantum: 0,
            fan_filters,
            fan_scale: 1.0 / (n_fan as f64).sqrt(),
            fan_r_off,
            fan_th_off,
            scrape_filter,
            scrape_norm_scale,
            env_prev: 0.0,
            dir_prev: 0.0,
            d_prev: None,
            env_next: 0.0,
            dir_next: 0.0,
            d_next: None,
            choke_direct_env: 1.0,
            choke_direct_mult: (-42.0 * dt).exp(),
            friction_force_scale,
            direct_gain_scale,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.sample_in_quantum = 0;
        self.rng_fric =
            Xoshiro256PlusPlus::from_seed_and_domain(self.params.seed, DOMAIN_BRUSH_FRICTION);
        self.rng_scrape =
            Xoshiro256PlusPlus::from_seed_and_domain(self.params.seed, DOMAIN_BRUSH_SCRAPE);
        for f in &mut self.fan_filters {
            f.reset();
        }
        self.scrape_filter.reset();
        self.env_prev = 0.0;
        self.dir_prev = 0.0;
        self.d_prev = None;
        self.env_next = 0.0;
        self.dir_next = 0.0;
        self.d_next = None;
        self.choke_direct_env = 1.0;
    }

    fn eval_fan_drives(
        &self,
        t_eval: f64,
        gestures: &[BrushGesture],
        bank: &ModeBank,
        active_indices: &[usize],
    ) -> (f64, f64, Option<Vec<Vec<f64>>>) {
        let mut env_sum = 0.0_f64;
        let mut dir_sum = 0.0_f64;
        let mut r_acc = 0.0_f64;
        let mut th_acc = 0.0_f64;
        let mut w_acc = 0.0_f64;

        for g in gestures {
            let (ev_g, r_g, th_g, spd_g) = eval_brush_gesture_state(g, t_eval, &self.params);
            if ev_g > 1e-6 {
                let g_mult = if self.is_hihat {
                    1.0
                } else {
                    match g.kind {
                        BrushGestureKind::Scrape => 1.35,
                        BrushGestureKind::Tap | BrushGestureKind::Slap => 0.75,
                        _ => 1.0,
                    }
                };
                let w_g = ev_g * (0.35 + 0.75 * spd_g) * g_mult;
                env_sum += w_g;
                if self.is_hihat {
                    dir_sum += ev_g * (0.30 + 0.80 * spd_g);
                } else {
                    let s_mult = if g.kind == BrushGestureKind::Scrape {
                        1.25
                    } else {
                        1.0
                    };
                    dir_sum += ev_g * (0.25 + 0.85 * spd_g) * s_mult;
                }
                r_acc += r_g * w_g;
                th_acc += th_g * w_g;
                w_acc += w_g;
            }
        }
        if w_acc <= 1e-7 {
            return (0.0, 0.0, None);
        }

        let r_m = (r_acc / w_acc).clamp(if self.is_hihat { 0.25 } else { 0.18 }, 0.96);
        let th_m = th_acc / w_acc;
        let r_safe = r_m.max(0.25);
        let n_fan = self.fan_filters.len();
        let mut d_mat = Vec::with_capacity(n_fan);
        for p_i in 0..n_fan {
            let rp =
                (r_m + self.fan_r_off[p_i]).clamp(if self.is_hihat { 0.16 } else { 0.12 }, 0.98);
            let thp = th_m + self.fan_th_off[p_i] / r_safe;
            let sp = bank.spatial_response(rp, thp);
            let mut row = Vec::with_capacity(active_indices.len());
            for &k in active_indices {
                row.push(sp[k] * bank.excitation_gains[k]);
            }
            d_mat.push(row);
        }
        (env_sum, dir_sum, Some(d_mat))
    }

    /// Step one sample of continuous Brush friction modal drive + gated direct wire scrape.
    ///
    /// Adds modal drive directly into `(z_re, z_im)` via `(b_re, b_im)` and returns the
    /// unscaled direct wire-scrape sample (strictly `0.0` when inactive or choked!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_sample(
        &mut self,
        sample_clock: u64,
        choked: bool,
        gestures: &[BrushGesture],
        bank: &ModeBank,
        active_indices: &[usize],
        b_re: &[f64],
        b_im: &[f64],
        z_re: &mut [f64],
        z_im: &mut [f64],
    ) -> f64 {
        if self.sample_in_quantum == 0 {
            if sample_clock == 0 {
                let (e0, d0, m0) = self.eval_fan_drives(0.0, gestures, bank, active_indices);
                self.env_prev = e0;
                self.dir_prev = d0;
                self.d_prev = m0;
            } else {
                self.env_prev = self.env_next;
                self.dir_prev = self.dir_next;
                self.d_prev = self.d_next.take();
            }
            let t_next = ((sample_clock + (self.quantum_len as u64)) as f64) * self.dt;
            let (e1, d1, m1) = self.eval_fan_drives(t_next, gestures, bank, active_indices);
            self.env_next = e1;
            self.dir_next = d1;
            self.d_next = m1;
        }

        // Advance deterministic noise streams on every sample
        let n_fan = self.fan_filters.len();
        let mut fan_s = [0.0_f64; 6];
        for (p_i, f) in self.fan_filters.iter_mut().enumerate() {
            fan_s[p_i] = f.process(self.rng_fric.next_normal_f64()) * self.fan_scale;
        }
        let scrape_raw = self
            .scrape_filter
            .process(self.rng_scrape.next_normal_f64())
            * self.scrape_norm_scale;

        if choked {
            self.choke_direct_env *= self.choke_direct_mult;
        }

        let mut direct_out = 0.0_f64;
        if (self.env_prev > 1e-7 || self.env_next > 1e-7) && self.params.pressure > 1e-6 && !choked
        {
            let alpha = (self.sample_in_quantum as f64) / (self.quantum_len as f64);
            let one_m = 1.0 - alpha;
            let env_t = self.env_prev * one_m + self.env_next * alpha;
            let m = self.mode_count;
            let scale = self.friction_force_scale * env_t;

            match (&self.d_prev, &self.d_next) {
                (Some(dp), Some(dn)) => {
                    for k in 0..m {
                        let mut fk = 0.0_f64;
                        for (p_i, &ns) in fan_s.iter().enumerate().take(n_fan) {
                            fk += ns * (one_m * dp[p_i][k] + alpha * dn[p_i][k]);
                        }
                        fk *= scale;
                        z_re[k] += b_re[k] * fk;
                        z_im[k] += b_im[k] * fk;
                    }
                }
                (Some(dp), None) => {
                    for k in 0..m {
                        let mut fk = 0.0_f64;
                        for (p_i, &ns) in fan_s.iter().enumerate().take(n_fan) {
                            fk += ns * dp[p_i][k];
                        }
                        fk *= scale;
                        z_re[k] += b_re[k] * fk;
                        z_im[k] += b_im[k] * fk;
                    }
                }
                (None, Some(dn)) => {
                    for k in 0..m {
                        let mut fk = 0.0_f64;
                        for (p_i, &ns) in fan_s.iter().enumerate().take(n_fan) {
                            fk += ns * dn[p_i][k];
                        }
                        fk *= scale;
                        z_re[k] += b_re[k] * fk;
                        z_im[k] += b_im[k] * fk;
                    }
                }
                (None, None) => {}
            }

            if self.params.direct_scrape_mix > 1e-6 {
                let dir_t = self.dir_prev * one_m + self.dir_next * alpha;
                direct_out =
                    self.direct_gain_scale * self.params.direct_scrape_mix * dir_t * scrape_raw;
            }
        }

        self.sample_in_quantum += 1;
        if self.sample_in_quantum >= self.quantum_len {
            self.sample_in_quantum = 0;
        }

        direct_out * self.choke_direct_env
    }

    #[allow(dead_code)]
    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brush_zero_pressure_and_zero_speed_produce_zero_envelope() {
        let bp = BrushParams::ride_v2();
        let g_sweep = BrushGesture {
            kind: BrushGestureKind::Sweep,
            start_s: 0.1,
            duration_s: 0.4,
            r_start: 0.55,
            theta_start: 0.0,
            r_end: 0.85,
            theta_end: 1.5,
            velocity: 0.7,
            pressure: 0.0,
            sweep_speed: 0.6,
            fade_s: 0.025,
        };
        assert_eq!(eval_brush_gesture_state(&g_sweep, 0.3, &bp).0, 0.0);

        let g_zero_spd = BrushGesture {
            pressure: 0.7,
            sweep_speed: 0.0,
            ..g_sweep
        };
        assert_eq!(eval_brush_gesture_state(&g_zero_spd, 0.3, &bp).0, 0.0);
    }

    #[test]
    fn mallet_presets_and_roll_events_validate_cleanly() {
        for name in &["soft_felt", "medium_felt", "hard_rubber"] {
            let p_h = MalletParams::from_preset_name(name, MalletMode::Hertz).unwrap();
            let p_s = MalletParams::from_preset_name(name, MalletMode::SmoothPulse).unwrap();
            p_h.validate().unwrap();
            p_s.validate().unwrap();
        }
        let roll =
            generate_mallet_roll_events(0.04, 2.0, 0.68, 16.0, 0.14, 0.88, 0.10, 0.86, 0.12, 5510);
        assert!(roll.len() >= 20);
        assert!(roll.windows(2).all(|w| w[0].time_s <= w[1].time_s));
    }
}
