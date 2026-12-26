//! Unified stateful Cymbalium synthesis engine separating Preset, Compute Quality,
//! Strike Model, and Stochastic Dynamics.
//!
//! Supported Compute Quality tiers in CY6b:
//! - `QualityTier::Light`: hammered mode bank + unidirectional Hertz-inspired force pulse.
//!   When `stochastic.enabled == false` and `choke_time_s.is_none()`, delegates directly
//!   to CY6a `LinearModalEngine` for guaranteed bit-for-bit regression parity.
//! - `QualityTier::MinimalHertz`: unhammered axisymmetric shell base bank + bidirectional
//!   Hertz + Lankarani–Nikravesh stick contact.
//! - `QualityTier::Standard`: hammered mode bank + bidirectional Hertz + Lankarani–Nikravesh
//!   stick contact.
//!
//! Unimplemented CY6c features (`full` nonlinear SAV, `hihat`, `sizzle`, `brush`, `mallet`,
//! `external`) are explicitly rejected with `CymbaliumError::UnsupportedFeature`.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use crate::error::{CymbaliumError, Result};
use crate::hertz::{ActiveHertzContact, HertzStickParams, StrikeContactDiagnostic};
use crate::json::parse_json;
use crate::mode_bank::ModeBank;
use crate::resonator::{EngineConfig, LinearModalEngine};
use crate::stochastic::{
    apply_strike_micro_variation, compute_mechanical_energy, StochasticConfig,
    StochasticDiagnostics, StochasticRuntime,
};
use crate::strike::{generate_strike_force, StrikeEvent};

/// Compute quality tier (strictly decoupled from instrument timbre preset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityTier {
    /// Linear modal bank + unidirectional force pulse (CY6a baseline).
    Light,
    /// Unhammered axisymmetric base bank + bidirectional Hertz contact.
    MinimalHertz,
    /// Hammered modal bank + bidirectional Hertz contact.
    Standard,
}

impl QualityTier {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "light" => Ok(Self::Light),
            "minimal-hertz" | "minimal_hertz" | "min-hertz" => Ok(Self::MinimalHertz),
            "standard" | "std" => Ok(Self::Standard),
            "full" | "nonlinear" | "sav" => Err(CymbaliumError::UnsupportedFeature(
                "compute quality 'full' (nonlinear SAV) is scheduled for CY6c and is not implemented in CY6b".into(),
            )),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown compute quality '{other}' (supported in CY6b: light, minimal-hertz, standard)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::MinimalHertz => "minimal-hertz",
            Self::Standard => "standard",
        }
    }

    pub fn default_strike_model(self) -> StrikeModel {
        match self {
            Self::Light => StrikeModel::Unidirectional,
            Self::MinimalHertz | Self::Standard => StrikeModel::BidirectionalHertz,
        }
    }
}

/// Stick-cymbal excitation model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrikeModel {
    /// CY6a unidirectional skewed Hertz-inspired force pulse.
    Unidirectional,
    /// CY6b bidirectional Hertz + Lankarani–Nikravesh hysteresis substep contact.
    BidirectionalHertz,
}

impl StrikeModel {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "unidirectional" | "pulse" | "uni" => Ok(Self::Unidirectional),
            "hertz" | "bidirectional" | "bidirectional-hertz" | "bidirectional_hertz" => {
                Ok(Self::BidirectionalHertz)
            }
            "brush" | "mallet" | "external" | "external-audio" | "sizzle" => {
                Err(CymbaliumError::UnsupportedFeature(format!(
                    "exciter/strike model '{s}' is scheduled for CY6c and is not implemented in CY6b"
                )))
            }
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown strike model '{other}' (supported in CY6b: unidirectional, hertz)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unidirectional => "unidirectional",
            Self::BidirectionalHertz => "bidirectional-hertz",
        }
    }
}

/// Explicitly reject unsupported future feature names (never silently ignored).
pub fn reject_unsupported_feature(name: &str) -> Result<()> {
    match name.to_ascii_lowercase().as_str() {
        "full" | "nonlinear" | "sav" | "hihat" | "hi-hat" | "sizzle" | "brush" | "mallet"
        | "external" | "external-audio" => Err(CymbaliumError::UnsupportedFeature(format!(
            "feature '{name}' is scheduled for CY6c and is not implemented in CY6b"
        ))),
        other => Err(CymbaliumError::InvalidParameter(format!(
            "unrecognized feature '{other}'"
        ))),
    }
}

/// Loaded cymbal preset bundling active (hammered) mode bank, optional unhammered base bank
/// for `MinimalHertz`, and physical `HertzStickParams`.
#[derive(Debug, Clone)]
pub struct CymbalPreset {
    pub preset_id: String,
    pub display_name: String,
    pub family: String,
    pub description: String,
    pub active_bank: ModeBank,
    pub base_bank: Option<ModeBank>,
    pub hertz_stick: HertzStickParams,
    pub default_adapt_zones: bool,
}

impl CymbalPreset {
    /// Load either a Preset JSON (`presets/*.json`) or a standalone `*.cmym.json` manifest.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let root = parse_json(&text)?;

        // Check for unsupported instrument families/features declared in preset JSON
        if let Some(fam) = root.opt_str("family")? {
            if matches!(fam.to_ascii_lowercase().as_str(), "hihat" | "hi-hat") {
                return Err(CymbaliumError::UnsupportedFeature(
                    "Hi-Hat Dual-Shell presets are scheduled for CY6c and are not implemented in CY6b".into(),
                ));
            }
        }
        if root.get("sizzle").is_some() || root.get("nonlinear_sav").is_some() {
            return Err(CymbaliumError::UnsupportedFeature(
                "preset specifies CY6c-only features (sizzle / nonlinear_sav) not implemented in CY6b".into(),
            ));
        }

        if let Some(rel_manifest) = root.opt_str("mode_manifest")? {
            let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
            let mut active_bank = ModeBank::load_manifest_file(&base_dir.join(rel_manifest))?;

            if let Some(g) = root.opt_f64("output_gain")? {
                if g <= 0.0 {
                    return Err(CymbaliumError::InvalidParameter(format!(
                        "preset output_gain must be > 0, got {g}"
                    )));
                }
                active_bank.manifest.normalization.output_gain = g;
            }
            if let Some(tc) = root.opt_f64("default_contact_time_ms")? {
                if tc <= 0.0 {
                    return Err(CymbaliumError::InvalidParameter(format!(
                        "preset default_contact_time_ms must be > 0, got {tc}"
                    )));
                }
                active_bank.manifest.normalization.default_contact_time_ms = tc;
            }

            let base_bank = if let Some(rel_base) = root.opt_str("base_mode_manifest")? {
                let mut bb = ModeBank::load_manifest_file(&base_dir.join(rel_base))?;
                bb.manifest.normalization.output_gain =
                    active_bank.manifest.normalization.output_gain;
                bb.manifest.normalization.default_contact_time_ms =
                    active_bank.manifest.normalization.default_contact_time_ms;
                Some(bb)
            } else {
                None
            };

            let hertz_stick = if let Some(hobj) = root.get("hertz_stick") {
                HertzStickParams::from_json(hobj)?
            } else {
                HertzStickParams::default()
            };

            let default_adapt_zones = root.opt_bool("default_adapt_zones")?.unwrap_or(false);
            let preset_id = root
                .opt_str("preset_id")?
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| active_bank.manifest.instrument_id.clone());
            let display_name = root
                .opt_str("display_name")?
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| active_bank.manifest.display_name.clone());
            let family = root
                .opt_str("family")?
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| active_bank.manifest.family.clone());
            let description = root
                .opt_str("description")?
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| active_bank.manifest.description.clone());

            return Ok(Self {
                preset_id,
                display_name,
                family,
                description,
                active_bank,
                base_bank,
                hertz_stick,
                default_adapt_zones,
            });
        }

        // Bare *.cmym.json manifest
        let active_bank = ModeBank::load_manifest_file(path)?;
        Ok(Self {
            preset_id: active_bank.manifest.instrument_id.clone(),
            display_name: active_bank.manifest.display_name.clone(),
            family: active_bank.manifest.family.clone(),
            description: active_bank.manifest.description.clone(),
            active_bank,
            base_bank: None,
            hertz_stick: HertzStickParams::default(),
            default_adapt_zones: false,
        })
    }

    /// Wrap an already-loaded `ModeBank` into a `CymbalPreset`.
    pub fn from_bank(bank: ModeBank, hertz_stick: HertzStickParams) -> Self {
        Self {
            preset_id: bank.manifest.instrument_id.clone(),
            display_name: bank.manifest.display_name.clone(),
            family: bank.manifest.family.clone(),
            description: bank.manifest.description.clone(),
            active_bank: bank,
            base_bank: None,
            hertz_stick,
            default_adapt_zones: false,
        }
    }

    /// Select the appropriate mode bank for the given quality tier.
    pub fn bank_for_quality(&self, quality: QualityTier) -> &ModeBank {
        match quality {
            QualityTier::MinimalHertz => self.base_bank.as_ref().unwrap_or(&self.active_bank),
            QualityTier::Light | QualityTier::Standard => &self.active_bank,
        }
    }
}

/// Complete engine configuration decoupling Preset from Compute Quality, Strike Model, and Stochastic DSP.
#[derive(Debug, Clone)]
pub struct CymbalEngineConfig {
    pub sample_rate: u32,
    pub quality: QualityTier,
    /// Optional explicit override for strike model; defaults from `quality`.
    pub strike_model: Option<StrikeModel>,
    pub stochastic: StochasticConfig,
    pub hertz_stick_override: Option<HertzStickParams>,
    pub output_gain_override: Option<f64>,
    pub contact_time_ms_override: Option<f64>,
    pub adapt_zones: bool,
    pub choke_time_s: Option<f64>,
}

impl CymbalEngineConfig {
    pub fn new(sample_rate: u32, quality: QualityTier) -> Self {
        Self {
            sample_rate,
            quality,
            strike_model: None,
            stochastic: StochasticConfig::off(),
            hertz_stick_override: None,
            output_gain_override: None,
            contact_time_ms_override: None,
            adapt_zones: false,
            choke_time_s: None,
        }
    }

    pub fn effective_strike_model(&self) -> StrikeModel {
        self.strike_model
            .unwrap_or_else(|| self.quality.default_strike_model())
    }
}

/// Scheduled strike queued for execution on the sample timeline.
#[derive(Debug, Clone)]
struct ScheduledStrike {
    start_sample: u64,
    event_index: usize,
    event: StrikeEvent,
    stick_params: HertzStickParams,
    /// Unidirectional pulse (populated only for `StrikeModel::Unidirectional`).
    pulse: Vec<f64>,
    /// Audio-unit spatial modal drive vector `spatial * excitation_gains` (active modes).
    audio_drive: Vec<f64>,
    /// Pre-multiplied SI spatial shape `spatial / sqrt(shell_mass_kg)` (active modes).
    phi_si: Vec<f64>,
    /// `sum_k audio_drive[k]^2` for energy accounting.
    drive_norm_sq: f64,
}

#[derive(Debug, Clone)]
enum EngineCore {
    /// Exact CY6a fast-path (`Unidirectional`, `Stochastic OFF`, no Choke): guaranteed bit-exact!
    LegacyLinear(Box<LinearModalEngine>),
    /// Deterministic Bidirectional Hertz (`Stochastic OFF`): exact `bidirectional_strike.py` parity!
    DeterministicHertz(Box<DeterministicHertzState>),
    /// Full CY6b streaming engine (`Stochastic ON`, or `Unidirectional` + Choke).
    Stochastic(Box<StochasticEngineState>),
}

#[derive(Debug, Clone)]
struct DeterministicHertzState {
    bank: ModeBank,
    sample_rate: u32,
    output_gain: f64,
    choke_sample: Option<u64>,
    choke_mult: f64,

    active_indices: Vec<usize>,
    muted_above_nyquist: usize,
    substeps: usize,

    a0_re: Vec<f64>,
    a0_im: Vec<f64>,
    a_sub_re: Vec<f64>,
    a_sub_im: Vec<f64>,
    b_sub_re: Vec<f64>,
    b_sub_im: Vec<f64>,
    gam_si_re: Vec<f64>,
    gam_si_im: Vec<f64>,
    omega_0: Vec<f64>,
    omega_d: Vec<f64>,
    sigma: Vec<f64>,

    z_si_re: Vec<f64>,
    z_si_im: Vec<f64>,
    sample_clock: u64,
    queued: Vec<ScheduledStrike>,
    active_contact: Option<ActiveHertzContact>,
    diagnostics: Vec<StrikeContactDiagnostic>,
}

#[derive(Debug, Clone)]
struct StochasticEngineState {
    bank: ModeBank,
    sample_rate: u32,
    dt: f64,
    output_gain: f64,
    ref_impulse_scale: f64,
    strike_model: StrikeModel,
    choke_sample: Option<u64>,
    choke_mult: f64,

    active_indices: Vec<usize>,
    muted_above_nyquist: usize,

    a0_re: Vec<f64>,
    a0_im: Vec<f64>,
    b0_re: Vec<f64>,
    b0_im: Vec<f64>,
    gam_re: Vec<f64>,
    gam_im: Vec<f64>,
    omega_0: Vec<f64>,
    omega_d: Vec<f64>,
    sigma: Vec<f64>,

    // Substep poles for Hertz contact tracker `z_track`
    substeps: usize,
    a_sub_re: Vec<f64>,
    a_sub_im: Vec<f64>,
    b_sub_re: Vec<f64>,
    b_sub_im: Vec<f64>,

    // Main audio-unit modal state `z`
    z_re: Vec<f64>,
    z_im: Vec<f64>,
    // Hertz SI contact tracker state `z_track` (fast analytical jump between strikes!)
    z_track_re: Vec<f64>,
    z_track_im: Vec<f64>,
    z_track_clock: u64,

    sample_clock: u64,
    queued: Vec<ScheduledStrike>,
    active_pulses: Vec<ScheduledStrike>,
    active_contact: Option<(ActiveHertzContact, Vec<f64>, f64)>, // (contact, audio_drive, drive_norm_sq)
    diagnostics: Vec<StrikeContactDiagnostic>,
    stoch: StochasticRuntime,
}

/// Unified stateful Cymbalium DSP engine (CY6b).
#[derive(Debug, Clone)]
pub struct CymbalEngine {
    quality: QualityTier,
    strike_model: StrikeModel,
    adapt_zones: bool,
    contact_time_ms_base: f64,
    base_hertz_stick: HertzStickParams,
    stochastic_cfg: StochasticConfig,
    event_counter: usize,
    core: EngineCore,
}

impl CymbalEngine {
    /// Construct a stateful `CymbalEngine` from a `CymbalPreset` and `CymbalEngineConfig`.
    pub fn new(preset: &CymbalPreset, config: CymbalEngineConfig) -> Result<Self> {
        if !(8_000..=384_000).contains(&config.sample_rate) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "sample_rate {} outside supported range 8000..=384000",
                config.sample_rate
            )));
        }
        config.stochastic.validate()?;
        if let Some(tc) = config.choke_time_s {
            if !tc.is_finite() || tc < 0.0 {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "choke_time_s must be finite and >= 0, got {tc}"
                )));
            }
        }

        let bank = preset.bank_for_quality(config.quality).clone();
        bank.validate()?;

        let strike_model = config.effective_strike_model();
        let base_hertz_stick = config
            .hertz_stick_override
            .clone()
            .unwrap_or_else(|| preset.hertz_stick.clone());
        base_hertz_stick.validate()?;

        let output_gain = config
            .output_gain_override
            .unwrap_or(bank.manifest.normalization.output_gain);
        if !output_gain.is_finite() || output_gain <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "output_gain must be finite and > 0, got {output_gain}"
            )));
        }

        let contact_time_ms_base = config
            .contact_time_ms_override
            .unwrap_or(bank.manifest.normalization.default_contact_time_ms);
        if !contact_time_ms_base.is_finite() || contact_time_ms_base <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "contact_time_ms_base must be finite and > 0, got {contact_time_ms_base}"
            )));
        }

        let shell_mass_kg = bank.manifest.geometry_material.shell_mass_kg;
        if !shell_mass_kg.is_finite() || shell_mass_kg <= 0.0 {
            return Err(CymbaliumError::InvalidModeData(format!(
                "shell_mass_kg must be finite and > 0, got {shell_mass_kg}"
            )));
        }

        // Strict CY6a bit-exact regression fast path:
        if strike_model == StrikeModel::Unidirectional
            && !config.stochastic.enabled
            && config.choke_time_s.is_none()
        {
            let lin_cfg = EngineConfig {
                sample_rate: config.sample_rate,
                output_gain_override: Some(output_gain),
                contact_time_ms_override: Some(contact_time_ms_base),
                adapt_zones: config.adapt_zones,
            };
            let lin = LinearModalEngine::new(bank, lin_cfg)?;
            return Ok(Self {
                quality: config.quality,
                strike_model,
                adapt_zones: config.adapt_zones,
                contact_time_ms_base,
                base_hertz_stick,
                stochastic_cfg: config.stochastic,
                event_counter: 0,
                core: EngineCore::LegacyLinear(Box::new(lin)),
            });
        }

        let dt = 1.0 / (config.sample_rate as f64);
        let substeps = base_hertz_stick.substeps;
        let dt_sub = dt / (substeps as f64);
        let nyquist_guard = 0.495 * (config.sample_rate as f64);
        let total_modes = bank.mode_count();
        let sqrt_m = shell_mass_kg.sqrt();
        let ref_imp = bank.manifest.normalization.reference_impulse_scale;

        let mut active_indices = Vec::with_capacity(total_modes);
        let mut muted_above_nyquist = 0usize;

        let mut a0_re = Vec::with_capacity(total_modes);
        let mut a0_im = Vec::with_capacity(total_modes);
        let mut b0_re = Vec::with_capacity(total_modes);
        let mut b0_im = Vec::with_capacity(total_modes);
        let mut a_sub_re = Vec::with_capacity(total_modes);
        let mut a_sub_im = Vec::with_capacity(total_modes);
        let mut b_sub_re = Vec::with_capacity(total_modes);
        let mut b_sub_im = Vec::with_capacity(total_modes);
        let mut gam_re = Vec::with_capacity(total_modes);
        let mut gam_im = Vec::with_capacity(total_modes);
        let mut gam_si_re = Vec::with_capacity(total_modes);
        let mut gam_si_im = Vec::with_capacity(total_modes);
        let mut omega_0 = Vec::with_capacity(total_modes);
        let mut omega_d = Vec::with_capacity(total_modes);
        let mut sigma = Vec::with_capacity(total_modes);

        for k in 0..total_modes {
            let f = bank.frequencies_hz[k];
            if f >= nyquist_guard {
                muted_above_nyquist += 1;
                continue;
            }
            let s = bank.decay_rates[k];
            let w0 = 2.0 * PI * f;
            let wd = (w0 * w0 - s * s).sqrt();
            let p_re = -s;
            let p_im = -wd;
            let denom = p_re * p_re + p_im * p_im;

            // Sample-rate ZOH coefficients
            let r_exp = (-s * dt).exp();
            let ang = wd * dt;
            let ar = r_exp * ang.cos();
            let ai = -r_exp * ang.sin();
            let br = ((ar - 1.0) * p_re + ai * p_im) / denom;
            let bi = (ai * p_re - (ar - 1.0) * p_im) / denom;

            // Substep ZOH coefficients
            let r_sub = (-s * dt_sub).exp();
            let ang_sub = wd * dt_sub;
            let asr = r_sub * ang_sub.cos();
            let asi = -r_sub * ang_sub.sin();
            let bsr = ((asr - 1.0) * p_re + asi * p_im) / denom;
            let bsi = (asi * p_re - (asr - 1.0) * p_im) / denom;

            // Radiation readout coefficients (audio units & SI units)
            let rw = bank.radiation_weights[k];
            let ph = bank.initial_phases[k];
            let g0_re = rw;
            let g0_im = -rw * (s / wd);
            let c_ph = ph.cos();
            let s_ph = ph.sin();
            let gr = g0_re * c_ph - g0_im * s_ph;
            let gi = g0_re * s_ph + g0_im * c_ph;

            let si_to_audio = (bank.excitation_gains[k] * sqrt_m) / ref_imp;

            active_indices.push(k);
            a0_re.push(ar);
            a0_im.push(ai);
            b0_re.push(br);
            b0_im.push(bi);
            a_sub_re.push(asr);
            a_sub_im.push(asi);
            b_sub_re.push(bsr);
            b_sub_im.push(bsi);
            gam_re.push(gr);
            gam_im.push(gi);
            gam_si_re.push(gr * si_to_audio);
            gam_si_im.push(gi * si_to_audio);
            omega_0.push(w0);
            omega_d.push(wd);
            sigma.push(s);
        }

        let m_act = active_indices.len();
        let choke_sample = config
            .choke_time_s
            .map(|t| (t * (config.sample_rate as f64)).round_ties_even() as u64);
        let choke_mult = (-38.0 * dt).exp();

        let core = if !config.stochastic.enabled && strike_model == StrikeModel::BidirectionalHertz
        {
            EngineCore::DeterministicHertz(Box::new(DeterministicHertzState {
                bank,
                sample_rate: config.sample_rate,
                output_gain,
                choke_sample,
                choke_mult,
                active_indices,
                muted_above_nyquist,
                substeps,
                a0_re,
                a0_im,
                a_sub_re,
                a_sub_im,
                b_sub_re,
                b_sub_im,
                gam_si_re,
                gam_si_im,
                omega_0,
                omega_d,
                sigma,
                z_si_re: vec![0.0; m_act],
                z_si_im: vec![0.0; m_act],
                sample_clock: 0,
                queued: Vec::new(),
                active_contact: None,
                diagnostics: Vec::new(),
            }))
        } else {
            let stoch = StochasticRuntime::new(
                config.stochastic.clone(),
                &bank,
                &active_indices,
                config.sample_rate,
                &a0_re,
                &a0_im,
                &b0_re,
                &b0_im,
            )?;
            EngineCore::Stochastic(Box::new(StochasticEngineState {
                bank,
                sample_rate: config.sample_rate,
                dt,
                output_gain,
                ref_impulse_scale: ref_imp,
                strike_model,
                choke_sample,
                choke_mult,
                active_indices,
                muted_above_nyquist,
                a0_re,
                a0_im,
                b0_re,
                b0_im,
                gam_re,
                gam_im,
                omega_0,
                omega_d,
                sigma,
                substeps,
                a_sub_re,
                a_sub_im,
                b_sub_re,
                b_sub_im,
                z_re: vec![0.0; m_act],
                z_im: vec![0.0; m_act],
                z_track_re: vec![0.0; m_act],
                z_track_im: vec![0.0; m_act],
                z_track_clock: 0,
                sample_clock: 0,
                queued: Vec::new(),
                active_pulses: Vec::new(),
                active_contact: None,
                diagnostics: Vec::new(),
                stoch,
            }))
        };

        Ok(Self {
            quality: config.quality,
            strike_model,
            adapt_zones: config.adapt_zones,
            contact_time_ms_base,
            base_hertz_stick,
            stochastic_cfg: config.stochastic,
            event_counter: 0,
            core,
        })
    }

    pub fn quality(&self) -> QualityTier {
        self.quality
    }

    pub fn strike_model(&self) -> StrikeModel {
        self.strike_model
    }

    pub fn bank(&self) -> &ModeBank {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.bank(),
            EngineCore::DeterministicHertz(s) => &s.bank,
            EngineCore::Stochastic(s) => &s.bank,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.sample_rate(),
            EngineCore::DeterministicHertz(s) => s.sample_rate,
            EngineCore::Stochastic(s) => s.sample_rate,
        }
    }

    pub fn active_mode_count(&self) -> usize {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.active_mode_count(),
            EngineCore::DeterministicHertz(s) => s.active_indices.len(),
            EngineCore::Stochastic(s) => s.active_indices.len(),
        }
    }

    pub fn muted_above_nyquist(&self) -> usize {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.muted_above_nyquist(),
            EngineCore::DeterministicHertz(s) => s.muted_above_nyquist,
            EngineCore::Stochastic(s) => s.muted_above_nyquist,
        }
    }

    /// Total instantaneous mechanical energy across active modes.
    pub fn total_mechanical_energy(&self) -> f64 {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.total_mechanical_energy(),
            EngineCore::DeterministicHertz(s) => {
                compute_mechanical_energy(&s.z_si_re, &s.z_si_im, &s.omega_0, &s.omega_d, &s.sigma)
            }
            EngineCore::Stochastic(s) => {
                compute_mechanical_energy(&s.z_re, &s.z_im, &s.omega_0, &s.omega_d, &s.sigma)
            }
        }
    }

    /// Completed bidirectional Hertz contact diagnostics.
    pub fn stick_diagnostics(&self) -> &[StrikeContactDiagnostic] {
        match &self.core {
            EngineCore::LegacyLinear(_) => &[],
            EngineCore::DeterministicHertz(s) => &s.diagnostics,
            EngineCore::Stochastic(s) => &s.diagnostics,
        }
    }

    /// Summary diagnostics from the stochastic DSP runtime.
    pub fn stochastic_diagnostics(&self) -> StochasticDiagnostics {
        match &self.core {
            EngineCore::LegacyLinear(_) | EngineCore::DeterministicHertz(_) => {
                StochasticDiagnostics::default()
            }
            EngineCore::Stochastic(s) => s.stoch.diagnostics(),
        }
    }

    /// Reset all modal states, contact states, PRNG streams, filters, and clocks to exact initial rest.
    pub fn reset(&mut self) {
        self.event_counter = 0;
        match &mut self.core {
            EngineCore::LegacyLinear(e) => e.reset(),
            EngineCore::DeterministicHertz(s) => {
                s.z_si_re.fill(0.0);
                s.z_si_im.fill(0.0);
                s.sample_clock = 0;
                s.queued.clear();
                s.active_contact = None;
                s.diagnostics.clear();
            }
            EngineCore::Stochastic(s) => {
                s.z_re.fill(0.0);
                s.z_im.fill(0.0);
                s.z_track_re.fill(0.0);
                s.z_track_im.fill(0.0);
                s.z_track_clock = 0;
                s.sample_clock = 0;
                s.queued.clear();
                s.active_pulses.clear();
                s.active_contact = None;
                s.diagnostics.clear();
                s.stoch.reset(&s.a0_re, &s.a0_im, &s.b0_re, &s.b0_im);
            }
        }
    }

    /// Schedule a single strike event on the engine timeline.
    pub fn schedule_strike(&mut self, event: &StrikeEvent) -> Result<()> {
        event.validate()?;
        if event.velocity <= 0.0 {
            return Ok(());
        }

        if let EngineCore::LegacyLinear(lin) = &mut self.core {
            self.event_counter += 1;
            return lin.schedule_strike(event);
        }

        let event_index = self.event_counter;
        self.event_counter += 1;

        let adapted = if self.adapt_zones {
            event.adapt_to_contract(&self.bank().manifest.normalization)
        } else {
            event.clone()
        };

        let (varied_ev, varied_stick) = if self.stochastic_cfg.enabled {
            apply_strike_micro_variation(
                &adapted,
                event_index,
                &self.base_hertz_stick,
                &self.stochastic_cfg,
            )
        } else {
            (adapted, self.base_hertz_stick.clone())
        };

        let sr = self.sample_rate();
        let start_sample = (varied_ev.time_s * (sr as f64)).round_ties_even() as u64;
        let inv_sqrt_m = 1.0 / self.bank().manifest.geometry_material.shell_mass_kg.sqrt();
        let spatial_full = self
            .bank()
            .spatial_response(varied_ev.radius_norm, varied_ev.angle_rad);

        let pulse = if self.strike_model == StrikeModel::Unidirectional {
            generate_strike_force(&varied_ev, sr, self.contact_time_ms_base)
        } else {
            Vec::new()
        };

        match &mut self.core {
            EngineCore::LegacyLinear(_) => unreachable!(),
            EngineCore::DeterministicHertz(s) => {
                let mut phi_si = Vec::with_capacity(s.active_indices.len());
                for &orig_k in &s.active_indices {
                    phi_si.push(spatial_full[orig_k] * inv_sqrt_m);
                }
                s.queued.push(ScheduledStrike {
                    start_sample,
                    event_index,
                    event: varied_ev,
                    stick_params: varied_stick,
                    pulse: Vec::new(),
                    audio_drive: Vec::new(),
                    phi_si,
                    drive_norm_sq: 0.0,
                });
                s.queued.sort_by_key(|q| (q.start_sample, q.event_index));
            }
            EngineCore::Stochastic(s) => {
                let m = s.active_indices.len();
                let mut audio_drive = Vec::with_capacity(m);
                let mut phi_si = Vec::with_capacity(m);
                let mut drive_norm_sq = 0.0_f64;
                for &orig_k in &s.active_indices {
                    let drv = spatial_full[orig_k] * s.bank.excitation_gains[orig_k];
                    audio_drive.push(drv);
                    phi_si.push(spatial_full[orig_k] * inv_sqrt_m);
                    drive_norm_sq += drv * drv;
                }
                s.queued.push(ScheduledStrike {
                    start_sample,
                    event_index,
                    event: varied_ev,
                    stick_params: varied_stick,
                    pulse,
                    audio_drive,
                    phi_si,
                    drive_norm_sq,
                });
                s.queued.sort_by_key(|q| (q.start_sample, q.event_index));
            }
        }
        Ok(())
    }

    /// Schedule a batch of strike events.
    pub fn schedule_strikes(&mut self, events: &[StrikeEvent]) -> Result<()> {
        for ev in events {
            self.schedule_strike(ev)?;
        }
        Ok(())
    }

    /// Render the next `out.len()` samples into `out`, preserving all continuous state.
    ///
    /// Strictly block-size invariant across all quality tiers, strike models, and stochastic modes!
    pub fn render_block(&mut self, out: &mut [f64]) {
        match &mut self.core {
            EngineCore::LegacyLinear(e) => e.render_block(out),
            EngineCore::DeterministicHertz(s) => render_deterministic_hertz_block(s, out),
            EngineCore::Stochastic(s) => render_stochastic_block(s, out),
        }
    }

    /// Convenience offline render of an event list into `Vec<f64>` of length `round(duration_s * sr)`.
    pub fn render_events_offline(
        &mut self,
        events: &[StrikeEvent],
        duration_s: f64,
    ) -> Result<Vec<f64>> {
        if !duration_s.is_finite() || duration_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "duration_s must be finite and >= 0, got {duration_s}"
            )));
        }
        self.reset();
        self.schedule_strikes(events)?;
        let n_samples = (duration_s * (self.sample_rate() as f64)).round_ties_even() as usize;
        let mut buf = vec![0.0_f64; n_samples];
        self.render_block(&mut buf);
        // Finalize any still-open contact at end of offline buffer so diagnostics are complete
        match &mut self.core {
            EngineCore::DeterministicHertz(s) => {
                if let Some(c) = s.active_contact.take() {
                    s.diagnostics.push(c.finalize(s.sample_rate));
                }
            }
            EngineCore::Stochastic(s) => {
                if let Some((c, _, _)) = s.active_contact.take() {
                    s.diagnostics.push(c.finalize(s.sample_rate));
                }
            }
            EngineCore::LegacyLinear(_) => {}
        }
        Ok(buf)
    }
}

fn render_deterministic_hertz_block(s: &mut DeterministicHertzState, out: &mut [f64]) {
    let m = s.z_si_re.len();
    let gain = s.output_gain;

    for slot in out.iter_mut() {
        let n = s.sample_clock;
        let choked = s.choke_sample.is_some_and(|c| n >= c);

        // Activate any strike starting at sample `n` (finishing any prior active contact first)
        while let Some(front) = s.queued.first() {
            if front.start_sample > n {
                break;
            }
            let strike = s.queued.remove(0);
            if let Some(prev) = s.active_contact.take() {
                s.diagnostics.push(prev.finalize(s.sample_rate));
            }
            if strike.start_sample == n {
                let mut sp = strike.stick_params;
                sp.substeps = s.substeps;
                let contact = ActiveHertzContact::begin(
                    strike.event_index,
                    &strike.event,
                    &sp,
                    n,
                    s.sample_rate,
                    strike.phi_si,
                    &s.b_sub_re,
                    &s.b_sub_im,
                    &s.z_si_re,
                    &s.z_si_im,
                    &s.sigma,
                    &s.omega_d,
                );
                s.active_contact = Some(contact);
            }
        }

        if let Some(contact) = &mut s.active_contact {
            let (_, separated) = contact.step_sample(
                n,
                &s.a_sub_re,
                &s.a_sub_im,
                &mut s.z_si_re,
                &mut s.z_si_im,
                &s.sigma,
                &s.omega_d,
            );
            if choked {
                let cm = s.choke_mult;
                for k in 0..m {
                    s.z_si_re[k] *= cm;
                    s.z_si_im[k] *= cm;
                }
            }
            let mut y = 0.0_f64;
            for k in 0..m {
                y += s.gam_si_re[k] * s.z_si_re[k] - s.gam_si_im[k] * s.z_si_im[k];
            }
            *slot = y * gain;

            if separated {
                if let Some(done) = s.active_contact.take() {
                    s.diagnostics.push(done.finalize(s.sample_rate));
                }
            }
        } else {
            // Fast exact silence check when completely at rest
            let mut any_nonzero = false;
            for k in 0..m {
                if s.z_si_re[k] != 0.0 || s.z_si_im[k] != 0.0 {
                    any_nonzero = true;
                    break;
                }
            }
            if !any_nonzero {
                *slot = 0.0;
                s.sample_clock = n + 1;
                continue;
            }

            if !choked {
                for k in 0..m {
                    let zr = s.z_si_re[k];
                    let zi = s.z_si_im[k];
                    let ar = s.a0_re[k];
                    let ai = s.a0_im[k];
                    s.z_si_re[k] = ar * zr - ai * zi;
                    s.z_si_im[k] = ar * zi + ai * zr;
                }
            } else {
                let cm = s.choke_mult;
                for k in 0..m {
                    let zr = s.z_si_re[k];
                    let zi = s.z_si_im[k];
                    let ar = s.a0_re[k] * cm;
                    let ai = s.a0_im[k] * cm;
                    s.z_si_re[k] = ar * zr - ai * zi;
                    s.z_si_im[k] = ar * zi + ai * zr;
                }
            }
            let mut y = 0.0_f64;
            for k in 0..m {
                y += s.gam_si_re[k] * s.z_si_re[k] - s.gam_si_im[k] * s.z_si_im[k];
            }
            *slot = y * gain;
        }

        s.sample_clock = n + 1;
    }
}

fn render_stochastic_block(s: &mut StochasticEngineState, out: &mut [f64]) {
    let m = s.z_re.len();
    let gain = s.output_gain;

    for slot in out.iter_mut() {
        let n = s.sample_clock;
        let choked = s.choke_sample.is_some_and(|c| n >= c);

        // 1. Fixed internal control-quantum update (Mechanisms C, D, and energy gating)
        s.stoch.maybe_update_quantum(
            choked,
            &mut s.z_re,
            &mut s.z_im,
            &s.omega_0,
            &s.omega_d,
            &s.sigma,
        );

        // 2. Activate any strikes scheduled at sample `n`
        while let Some(front) = s.queued.first() {
            if front.start_sample > n {
                break;
            }
            let strike = s.queued.remove(0);
            if strike.start_sample != n {
                continue;
            }
            s.stoch.on_strike_onset(strike.event.velocity);

            match s.strike_model {
                StrikeModel::Unidirectional => {
                    if !strike.pulse.is_empty() {
                        s.active_pulses.push(strike);
                    }
                }
                StrikeModel::BidirectionalHertz => {
                    if let Some((prev, _, _)) = s.active_contact.take() {
                        s.diagnostics.push(prev.finalize(s.sample_rate));
                    }
                    // Analytically advance SI contact tracker `z_track` from `z_track_clock` to `n`
                    if n > s.z_track_clock {
                        let dt_jump = ((n - s.z_track_clock) as f64) * s.dt;
                        for k in 0..m {
                            let r = (-s.sigma[k] * dt_jump).exp();
                            let ang = s.omega_d[k] * dt_jump;
                            let er = r * ang.cos();
                            let ei = -r * ang.sin();
                            let zr = s.z_track_re[k];
                            let zi = s.z_track_im[k];
                            s.z_track_re[k] = er * zr - ei * zi;
                            s.z_track_im[k] = er * zi + ei * zr;
                        }
                        s.z_track_clock = n;
                    }
                    let mut sp = strike.stick_params;
                    sp.substeps = s.substeps;
                    let contact = ActiveHertzContact::begin(
                        strike.event_index,
                        &strike.event,
                        &sp,
                        n,
                        s.sample_rate,
                        strike.phi_si,
                        &s.b_sub_re,
                        &s.b_sub_im,
                        &s.z_track_re,
                        &s.z_track_im,
                        &s.sigma,
                        &s.omega_d,
                    );
                    s.active_contact = Some((contact, strike.audio_drive, strike.drive_norm_sq));
                }
            }
        }

        // 3. Advance modal state `z = (a_cur * choke_mult) * z`
        let cm = if choked { s.choke_mult } else { 1.0 };
        {
            let (a_re, a_im, _, _) = s.stoch.active_poles();
            for k in 0..m {
                let zr = s.z_re[k];
                let zi = s.z_im[k];
                let ar = a_re[k] * cm;
                let ai = a_im[k] * cm;
                s.z_re[k] = ar * zr - ai * zi;
                s.z_im[k] = ar * zi + ai * zr;
            }
        }

        // 4. Add primary strike drive (Unidirectional pulse OR resolved Hertz contact force)
        match s.strike_model {
            StrikeModel::Unidirectional => {
                if !s.active_pulses.is_empty() {
                    let (_, _, b_re, b_im) = s.stoch.active_poles();
                    let mut strike_e = 0.0_f64;
                    for p in &s.active_pulses {
                        let off = (n - p.start_sample) as usize;
                        if off < p.pulse.len() {
                            let f_n = p.pulse[off];
                            if f_n != 0.0 {
                                for k in 0..m {
                                    let fk = f_n * p.audio_drive[k];
                                    s.z_re[k] += b_re[k] * fk;
                                    s.z_im[k] += b_im[k] * fk;
                                }
                                strike_e += f_n * f_n * p.drive_norm_sq;
                            }
                        }
                    }
                    if strike_e > 0.0 {
                        s.stoch.record_strike_energy(strike_e);
                    }
                    s.active_pulses
                        .retain(|p| p.start_sample + (p.pulse.len() as u64) > n + 1);
                }
            }
            StrikeModel::BidirectionalHertz => {
                if let Some((contact, audio_drive, drive_norm_sq)) = &mut s.active_contact {
                    let (f_avg_n, separated) = contact.step_sample(
                        n,
                        &s.a_sub_re,
                        &s.a_sub_im,
                        &mut s.z_track_re,
                        &mut s.z_track_im,
                        &s.sigma,
                        &s.omega_d,
                    );
                    s.z_track_clock = n + 1;

                    let f_48 = f_avg_n / s.ref_impulse_scale;
                    if f_48 != 0.0 {
                        let (_, _, b_re, b_im) = s.stoch.active_poles();
                        for k in 0..m {
                            let fk = f_48 * audio_drive[k];
                            s.z_re[k] += b_re[k] * fk;
                            s.z_im[k] += b_im[k] * fk;
                        }
                        s.stoch.record_strike_energy(f_48 * f_48 * *drive_norm_sq);
                    }

                    if separated {
                        if let Some((done, _, _)) = s.active_contact.take() {
                            s.diagnostics.push(done.finalize(s.sample_rate));
                        }
                    }
                }
            }
        }

        // 5. Mechanism A noise excitation + Mechanism E direct HF shimmer
        let direct_unscaled =
            s.stoch
                .step_noise_excitation_and_shimmer(choked, &mut s.z_re, &mut s.z_im);

        // 6. Readout modal + direct shimmer audio
        let mut y_modal = 0.0_f64;
        for k in 0..m {
            y_modal += s.gam_re[k] * s.z_re[k] - s.gam_im[k] * s.z_im[k];
        }
        let modal_scaled = y_modal * gain;
        let direct_scaled = direct_unscaled * gain;
        s.stoch.record_output_energy(modal_scaled, direct_scaled);
        *slot = modal_scaled + direct_scaled;

        s.sample_clock = n + 1;
    }
}
