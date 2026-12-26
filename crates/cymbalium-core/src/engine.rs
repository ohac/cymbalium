//! Unified stateful Cymbalium synthesis engine (CY6c).
//!
//! Decouples Instrument Preset, Compute Quality (`Light`, `MinimalHertz`, `Standard`, `Full`),
//! Exciter (`Stick`, `Mallet`, `Brush`, `External Audio`), Stochastic Dynamics (A–E), and
//! Sizzle Add-on (`Rivet` / `Chain`), while guaranteeing:
//! - 100% bit-for-bit CY6a regression (`Light` + `Unidirectional` + all add-ons OFF)
//! - 100% bit-for-bit CY6b regression (`MinimalHertz` / `Standard` + `BidirectionalHertz` + all add-ons OFF)
//! - Strict block-size invariance across every mode, exciter, sizzle, external audio, and SAV path
//! - Deterministic same-sample event priority order:
//!   `(sample_offset, priority, insertion_idx)` where `0 = Choke`, `1 = Stick/Mallet`,
//!   `2 = Brush micro-impact`, `3 = External audio sample injection`.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use crate::error::{CymbaliumError, Result};
use crate::exciters::{
    build_brush_micro_impacts, generate_mallet_smooth_pulse, mallet_patch_spatial_response,
    BrushDiagnostics, BrushGesture, BrushParams, BrushStreamingRuntime, MalletMode, MalletParams,
};
use crate::external::{preprocess_external_samples, ExternalChannelConfig};
use crate::hertz::{ActiveHertzContact, HertzStickParams, StrikeContactDiagnostic};
use crate::json::parse_json;
use crate::mode_bank::ModeBank;
use crate::nonlinear_sav::{NonlinearCouplingBank, SavDiagnostics, SavNonlinearState};
use crate::resonator::{EngineConfig, LinearModalEngine};
use crate::sizzle::{SizzleConfig, SizzleDiagnostics, SizzleProcessor};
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
    /// Hybrid Full Nonlinear SAV (coupled modes) + linear ZOH (remaining modes) (CY6c).
    Full,
}

impl QualityTier {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "light" => Ok(Self::Light),
            "minimal-hertz" | "minimal_hertz" | "min-hertz" => Ok(Self::MinimalHertz),
            "standard" | "std" => Ok(Self::Standard),
            "full" | "nonlinear" | "sav" => Ok(Self::Full),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown compute quality '{other}' (expected light, minimal-hertz, standard, or full)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::MinimalHertz => "minimal-hertz",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }

    pub fn default_strike_model(self) -> StrikeModel {
        match self {
            Self::Light => StrikeModel::Unidirectional,
            Self::MinimalHertz | Self::Standard | Self::Full => StrikeModel::BidirectionalHertz,
        }
    }
}

/// Discrete impact excitation model for strikes/mallet hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrikeModel {
    /// CY6a unidirectional skewed Hertz-inspired stick force pulse.
    Unidirectional,
    /// CY6b bidirectional Hertz + Lankarani–Nikravesh hysteresis substep stick contact.
    BidirectionalHertz,
    /// CY6c bidirectional Hertz mallet contact with finite-area spatial averaging.
    MalletHertz,
    /// CY6c lightweight smooth raised-sine mallet pulse with finite-area spatial averaging.
    MalletSmoothPulse,
}

impl StrikeModel {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "unidirectional" | "pulse" | "uni" => Ok(Self::Unidirectional),
            "hertz" | "bidirectional" | "bidirectional-hertz" | "bidirectional_hertz" => {
                Ok(Self::BidirectionalHertz)
            }
            "mallet" | "mallet-hertz" | "mallet_hertz" => Ok(Self::MalletHertz),
            "mallet-pulse" | "mallet_pulse" | "mallet-smooth-pulse" | "mallet_smooth_pulse" => {
                Ok(Self::MalletSmoothPulse)
            }
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown strike model '{other}' (expected unidirectional, hertz, mallet-hertz, or mallet-pulse)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unidirectional => "unidirectional",
            Self::BidirectionalHertz => "bidirectional-hertz",
            Self::MalletHertz => "mallet-hertz",
            Self::MalletSmoothPulse => "mallet-smooth-pulse",
        }
    }
}

/// Explicitly reject unrecognized or unimplemented future feature names (never silently ignored).
pub fn reject_unsupported_feature(name: &str) -> Result<()> {
    match name.to_ascii_lowercase().as_str() {
        "wasm-simd" | "functone-abi" | "clap" | "vst3" | "gui" => {
            Err(CymbaliumError::UnsupportedFeature(format!(
                "feature '{name}' is deferred to CY6d / CY7 and is not implemented in CY6c"
            )))
        }
        other => Err(CymbaliumError::InvalidParameter(format!(
            "unrecognized feature '{other}'"
        ))),
    }
}

/// Loaded cymbal preset bundling active mode bank, optional unhammered base bank,
/// optional `CMYN` v1 nonlinear SAV coupling bank, and physical `HertzStickParams`.
#[derive(Debug, Clone)]
pub struct CymbalPreset {
    pub preset_id: String,
    pub display_name: String,
    pub family: String,
    pub description: String,
    pub active_bank: ModeBank,
    pub base_bank: Option<ModeBank>,
    pub nonlinear_bank: Option<NonlinearCouplingBank>,
    pub hertz_stick: HertzStickParams,
    pub default_adapt_zones: bool,
}

impl CymbalPreset {
    /// Load either a Preset JSON (`presets/*.json`) or a standalone `*.cmym.json` manifest.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let root = parse_json(&text)?;

        if root.get("top_mode_manifest").is_some() {
            return Err(CymbaliumError::InvalidParameter(
                "file is a Dual-Shell Hi-Hat preset; load it with HiHatPreset::load_from_path"
                    .into(),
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

            let nonlinear_bank = if let Some(rel_nl) = root.opt_str("nonlinear_manifest")? {
                let nl = NonlinearCouplingBank::load_manifest_file(&base_dir.join(rel_nl))?;
                nl.validate_against_mode_bank(&active_bank)?;
                Some(nl)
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
                nonlinear_bank,
                hertz_stick,
                default_adapt_zones,
            });
        }

        let active_bank = ModeBank::load_manifest_file(path)?;
        Ok(Self {
            preset_id: active_bank.manifest.instrument_id.clone(),
            display_name: active_bank.manifest.display_name.clone(),
            family: active_bank.manifest.family.clone(),
            description: active_bank.manifest.description.clone(),
            active_bank,
            base_bank: None,
            nonlinear_bank: None,
            hertz_stick: HertzStickParams::default(),
            default_adapt_zones: false,
        })
    }

    pub fn from_bank(bank: ModeBank, hertz_stick: HertzStickParams) -> Self {
        Self {
            preset_id: bank.manifest.instrument_id.clone(),
            display_name: bank.manifest.display_name.clone(),
            family: bank.manifest.family.clone(),
            description: bank.manifest.description.clone(),
            active_bank: bank,
            base_bank: None,
            nonlinear_bank: None,
            hertz_stick,
            default_adapt_zones: false,
        }
    }

    pub fn bank_for_quality(&self, quality: QualityTier) -> &ModeBank {
        match quality {
            QualityTier::MinimalHertz => self.base_bank.as_ref().unwrap_or(&self.active_bank),
            QualityTier::Light | QualityTier::Standard | QualityTier::Full => &self.active_bank,
        }
    }
}

/// Complete engine configuration decoupling Preset from Quality, Exciter, Stochastic DSP, and Sizzle.
#[derive(Debug, Clone)]
pub struct CymbalEngineConfig {
    pub sample_rate: u32,
    pub quality: QualityTier,
    pub strike_model: Option<StrikeModel>,
    pub stochastic: StochasticConfig,
    pub sizzle: SizzleConfig,
    pub mallet: Option<MalletParams>,
    pub brush: Option<BrushParams>,
    pub dry_mix: f64,
    pub hertz_stick_override: Option<HertzStickParams>,
    pub output_gain_override: Option<f64>,
    pub contact_time_ms_override: Option<f64>,
    pub adapt_zones: bool,
    pub choke_time_s: Option<f64>,
    /// Optional override for SAV `relaxation_factor` (e.g. `Some(0.0)` for linear-limit verification).
    pub sav_relaxation_override: Option<f64>,
    /// Optional undamped SAV mode for exact conservative energy tests.
    pub sav_disable_damping: bool,
}

impl CymbalEngineConfig {
    pub fn new(sample_rate: u32, quality: QualityTier) -> Self {
        Self {
            sample_rate,
            quality,
            strike_model: None,
            stochastic: StochasticConfig::off(),
            sizzle: SizzleConfig::off(),
            mallet: None,
            brush: None,
            dry_mix: 0.0,
            hertz_stick_override: None,
            output_gain_override: None,
            contact_time_ms_override: None,
            adapt_zones: false,
            choke_time_s: None,
            sav_relaxation_override: None,
            sav_disable_damping: false,
        }
    }

    pub fn effective_strike_model(&self) -> StrikeModel {
        if let Some(m) = self.strike_model {
            return m;
        }
        if let Some(mp) = &self.mallet {
            return match mp.mode {
                MalletMode::Hertz => StrikeModel::MalletHertz,
                MalletMode::SmoothPulse => StrikeModel::MalletSmoothPulse,
            };
        }
        self.quality.default_strike_model()
    }
}

/// Scheduled strike/mallet/micro-impact event queued on the engine sample timeline.
#[derive(Debug, Clone)]
struct ScheduledStrike {
    start_sample: u64,
    /// Priority for same-sample ordering: `1 = Stick/Mallet`, `2 = Brush micro-impact`.
    priority: u8,
    event_index: usize,
    event: StrikeEvent,
    stick_params: HertzStickParams,
    is_hertz_contact: bool,
    pulse: Vec<f64>,
    audio_drive: Vec<f64>,
    phi_si: Vec<f64>,
    drive_norm_sq: f64,
}

/// Scheduled external audio excitation channel on engine sample timeline.
#[derive(Debug, Clone)]
struct ScheduledExternalChannel {
    start_sample: u64,
    samples: Vec<f64>,
    audio_drive: Vec<f64>,
    phi_si_coupled: Vec<f64>,
    force_scale: f64,
}

#[derive(Debug, Clone)]
enum EngineCore {
    /// Exact CY6a fast-path (`Light`, `Unidirectional`, all add-ons OFF): guaranteed bit-exact!
    LegacyLinear(Box<LinearModalEngine>),
    /// Exact CY6b fast-path (`MinimalHertz`/`Standard`, `BidirectionalHertz`, all add-ons OFF): bit-exact!
    DeterministicHertz(Box<DeterministicHertzState>),
    /// Full CY6c Unified Engine (Stochastic A–E, Sizzle, Mallet, Brush, External Audio, Choke).
    Unified(Box<UnifiedEngineState>),
    /// Full CY6c Nonlinear SAV Hybrid Engine (`QualityTier::Full`).
    FullSav(Box<FullSavEngineState>),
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
struct UnifiedEngineState {
    bank: ModeBank,
    sample_rate: u32,
    dt: f64,
    output_gain: f64,
    dry_mix: f64,
    ref_impulse_scale: f64,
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

    substeps: usize,
    a_sub_re: Vec<f64>,
    a_sub_im: Vec<f64>,
    b_sub_re: Vec<f64>,
    b_sub_im: Vec<f64>,

    // Main audio-unit modal state `z`
    z_re: Vec<f64>,
    z_im: Vec<f64>,
    // Hertz SI contact tracker state `z_track`
    z_track_re: Vec<f64>,
    z_track_im: Vec<f64>,
    z_track_clock: u64,

    sample_clock: u64,
    queued: Vec<ScheduledStrike>,
    active_pulses: Vec<ScheduledStrike>,
    active_contact: Option<(ActiveHertzContact, Vec<f64>, f64)>,
    diagnostics: Vec<StrikeContactDiagnostic>,

    // Composable CY6b/CY6c sub-runtimes
    stoch: StochasticRuntime,
    sizzle: Option<SizzleProcessor>,
    brush_params: Option<BrushParams>,
    brush_gestures: Vec<BrushGesture>,
    brush_runtime: Option<BrushStreamingRuntime>,
    brush_micro_count: usize,
    brush_direct_rms_sq: f64,
    modal_rms_sq: f64,
    external_channels: Vec<ScheduledExternalChannel>,
}

#[derive(Debug, Clone)]
struct FullSavEngineState {
    bank: ModeBank,
    sample_rate: u32,
    output_gain: f64,
    dry_mix: f64,
    choke_sample: Option<u64>,
    choke_mult: f64,

    // Full modal surface contact tracker `z_track` (for exact Bidirectional Hertz!)
    all_active_indices: Vec<usize>,
    muted_above_nyquist: usize,
    substeps_int: usize,
    a_sub_re: Vec<f64>,
    a_sub_im: Vec<f64>,
    b_sub_re: Vec<f64>,
    b_sub_im: Vec<f64>,
    omega_d_all: Vec<f64>,
    sigma_all: Vec<f64>,
    z_track_re: Vec<f64>,
    z_track_im: Vec<f64>,
    z_track_clock_int: u64,

    // Nonlinear SAV integrator for `coupled_indices`
    sav: SavNonlinearState,
    /// Map from `k_nl` (0..N_nl) -> `all_active_indices` position
    coupled_pos_in_all: Vec<usize>,

    // Exact linear ZOH resonator for remaining `M - N_nl` modes (48 kHz audio rate)
    lin_orig_indices: Vec<usize>,
    lin_a_re: Vec<f64>,
    lin_a_im: Vec<f64>,
    lin_b_re: Vec<f64>,
    lin_b_im: Vec<f64>,
    lin_gam_re: Vec<f64>,
    lin_gam_im: Vec<f64>,
    lin_z_re: Vec<f64>,
    lin_z_im: Vec<f64>,
    /// Delay-line matching `StreamingDecimator`'s causal group delay (`12` samples when `ov > 1`)
    /// so the 48 SAV coupled modes and remaining linear modes arrive in exact phase alignment!
    lin_delay_ring: Vec<f64>,
    lin_delay_head: usize,

    sample_clock: u64,
    queued: Vec<ScheduledStrike>,
    active_pulses: Vec<ScheduledStrike>,
    active_contact: Option<(ActiveHertzContact, Vec<f64>, Vec<f64>)>, // (contact, phi_si_coupled, lin_audio_drive)
    external_channels: Vec<ScheduledExternalChannel>,
    diagnostics: Vec<StrikeContactDiagnostic>,
}

/// Unified stateful Cymbalium DSP engine (CY6c).
#[derive(Debug, Clone)]
pub struct CymbalEngine {
    quality: QualityTier,
    strike_model: StrikeModel,
    adapt_zones: bool,
    contact_time_ms_base: f64,
    base_hertz_stick: HertzStickParams,
    mallet_params: Option<MalletParams>,
    stochastic_cfg: StochasticConfig,
    sizzle_cfg: SizzleConfig,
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
        config.sizzle.validate()?;
        if let Some(mp) = &config.mallet {
            mp.validate()?;
        }
        if let Some(bp) = &config.brush {
            bp.validate()?;
        }
        if !config.dry_mix.is_finite() || !(0.0..=2.0).contains(&config.dry_mix) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "dry_mix must be finite and in [0.0, 2.0], got {}",
                config.dry_mix
            )));
        }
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
        let mallet_params = match strike_model {
            StrikeModel::MalletHertz => Some(
                config
                    .mallet
                    .clone()
                    .unwrap_or_else(|| MalletParams::soft_felt(MalletMode::Hertz)),
            ),
            StrikeModel::MalletSmoothPulse => Some(
                config
                    .mallet
                    .clone()
                    .unwrap_or_else(|| MalletParams::soft_felt(MalletMode::SmoothPulse)),
            ),
            _ => config.mallet.clone(),
        };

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

        // --- Path 1: Full Nonlinear SAV (`QualityTier::Full`) ---
        if config.quality == QualityTier::Full {
            let nl_bank = preset.nonlinear_bank.clone().ok_or_else(|| {
                CymbaliumError::InvalidParameter(format!(
                    "preset '{}' does not include a CMYN nonlinear_manifest required for quality 'full'",
                    preset.preset_id
                ))
            })?;
            let core = build_full_sav_core(bank, nl_bank, &base_hertz_stick, &config, output_gain)?;
            return Ok(Self {
                quality: config.quality,
                strike_model,
                adapt_zones: config.adapt_zones,
                contact_time_ms_base,
                base_hertz_stick,
                mallet_params,
                stochastic_cfg: config.stochastic,
                sizzle_cfg: config.sizzle,
                event_counter: 0,
                core: EngineCore::FullSav(Box::new(core)),
            });
        }

        let has_addons = config.stochastic.enabled
            || config.sizzle.is_active()
            || config.brush.is_some()
            || mallet_params.is_some()
            || config.dry_mix > 0.0;

        // --- Path 2: CY6a Bit-Exact Fast Path ---
        if strike_model == StrikeModel::Unidirectional
            && !has_addons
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
                mallet_params,
                stochastic_cfg: config.stochastic,
                sizzle_cfg: config.sizzle,
                event_counter: 0,
                core: EngineCore::LegacyLinear(Box::new(lin)),
            });
        }

        // Precompute exact ZOH poles for active modes
        let dt = 1.0 / (config.sample_rate as f64);
        let substeps = mallet_params
            .as_ref()
            .map(|m| m.substeps)
            .unwrap_or(base_hertz_stick.substeps);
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

            let r_exp = (-s * dt).exp();
            let ang = wd * dt;
            let ar = r_exp * ang.cos();
            let ai = -r_exp * ang.sin();
            let br = ((ar - 1.0) * p_re + ai * p_im) / denom;
            let bi = (ai * p_re - (ar - 1.0) * p_im) / denom;

            let r_sub = (-s * dt_sub).exp();
            let ang_sub = wd * dt_sub;
            let asr = r_sub * ang_sub.cos();
            let asi = -r_sub * ang_sub.sin();
            let bsr = ((asr - 1.0) * p_re + asi * p_im) / denom;
            let bsi = (asi * p_re - (asr - 1.0) * p_im) / denom;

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

        // --- Path 3: CY6b Bit-Exact Deterministic Hertz Fast Path ---
        let core = if !has_addons && strike_model == StrikeModel::BidirectionalHertz {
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
            // --- Path 4: Full Unified CY6c Engine (Stochastic, Sizzle, Mallet, Brush, External) ---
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
            let sizzle = if config.sizzle.is_active() {
                Some(SizzleProcessor::new(
                    config.sizzle.clone(),
                    &bank,
                    &active_indices,
                    config.sample_rate,
                    config.stochastic.control_block_samples,
                )?)
            } else {
                None
            };
            let brush_runtime = if let Some(bp) = &config.brush {
                Some(BrushStreamingRuntime::new(
                    bp.clone(),
                    config.sample_rate,
                    m_act,
                    false,
                )?)
            } else {
                None
            };

            EngineCore::Unified(Box::new(UnifiedEngineState {
                bank,
                sample_rate: config.sample_rate,
                dt,
                output_gain,
                dry_mix: config.dry_mix,
                ref_impulse_scale: ref_imp,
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
                sizzle,
                brush_params: config.brush,
                brush_gestures: Vec::new(),
                brush_runtime,
                brush_micro_count: 0,
                brush_direct_rms_sq: 0.0,
                modal_rms_sq: 0.0,
                external_channels: Vec::new(),
            }))
        };

        Ok(Self {
            quality: config.quality,
            strike_model,
            adapt_zones: config.adapt_zones,
            contact_time_ms_base,
            base_hertz_stick,
            mallet_params,
            stochastic_cfg: config.stochastic,
            sizzle_cfg: config.sizzle,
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
            EngineCore::Unified(s) => &s.bank,
            EngineCore::FullSav(s) => &s.bank,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.sample_rate(),
            EngineCore::DeterministicHertz(s) => s.sample_rate,
            EngineCore::Unified(s) => s.sample_rate,
            EngineCore::FullSav(s) => s.sample_rate,
        }
    }

    pub fn active_mode_count(&self) -> usize {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.active_mode_count(),
            EngineCore::DeterministicHertz(s) => s.active_indices.len(),
            EngineCore::Unified(s) => s.active_indices.len(),
            EngineCore::FullSav(s) => s.all_active_indices.len(),
        }
    }

    pub fn muted_above_nyquist(&self) -> usize {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.muted_above_nyquist(),
            EngineCore::DeterministicHertz(s) => s.muted_above_nyquist,
            EngineCore::Unified(s) => s.muted_above_nyquist,
            EngineCore::FullSav(s) => s.muted_above_nyquist,
        }
    }

    pub fn total_mechanical_energy(&self) -> f64 {
        match &self.core {
            EngineCore::LegacyLinear(e) => e.total_mechanical_energy(),
            EngineCore::DeterministicHertz(s) => {
                compute_mechanical_energy(&s.z_si_re, &s.z_si_im, &s.omega_0, &s.omega_d, &s.sigma)
            }
            EngineCore::Unified(s) => {
                compute_mechanical_energy(&s.z_re, &s.z_im, &s.omega_0, &s.omega_d, &s.sigma)
            }
            EngineCore::FullSav(s) => s.sav.diagnostics().final_physical_energy_j,
        }
    }

    pub fn stick_diagnostics(&self) -> &[StrikeContactDiagnostic] {
        match &self.core {
            EngineCore::LegacyLinear(_) => &[],
            EngineCore::DeterministicHertz(s) => &s.diagnostics,
            EngineCore::Unified(s) => &s.diagnostics,
            EngineCore::FullSav(s) => &s.diagnostics,
        }
    }

    pub fn stochastic_diagnostics(&self) -> StochasticDiagnostics {
        match &self.core {
            EngineCore::Unified(s) => s.stoch.diagnostics(),
            _ => StochasticDiagnostics::default(),
        }
    }

    pub fn sizzle_diagnostics(&self) -> SizzleDiagnostics {
        match &self.core {
            EngineCore::Unified(s) => s
                .sizzle
                .as_ref()
                .map(SizzleProcessor::diagnostics)
                .unwrap_or_default(),
            _ => SizzleDiagnostics::default(),
        }
    }

    pub fn brush_diagnostics(&self) -> BrushDiagnostics {
        match &self.core {
            EngineCore::Unified(s) => {
                let m_rms = if s.sample_clock > 0 {
                    (s.modal_rms_sq / (s.sample_clock as f64)).sqrt()
                } else {
                    0.0
                };
                let b_rms = if s.sample_clock > 0 {
                    (s.brush_direct_rms_sq / (s.sample_clock as f64)).sqrt()
                } else {
                    0.0
                };
                BrushDiagnostics {
                    num_gestures: s.brush_gestures.len(),
                    num_micro_impacts: s.brush_micro_count,
                    direct_scrape_rms_ratio: b_rms / m_rms.max(1e-12),
                }
            }
            _ => BrushDiagnostics::default(),
        }
    }

    pub fn sav_diagnostics(&self) -> Option<SavDiagnostics> {
        match &self.core {
            EngineCore::FullSav(s) => Some(s.sav.diagnostics().clone()),
            _ => None,
        }
    }

    /// Upgrade a fast-path core (`LegacyLinear` / `DeterministicHertz`) into `Unified` on demand
    /// when Brush gestures or External Audio channels are added dynamically to an instance!
    fn promote_to_unified(&mut self) -> Result<()> {
        if matches!(self.core, EngineCore::Unified(_) | EngineCore::FullSav(_)) {
            return Ok(());
        }
        let bank = self.bank().clone();
        let sr = self.sample_rate();
        let output_gain = match &self.core {
            EngineCore::LegacyLinear(e) => e.bank().manifest.normalization.output_gain,
            EngineCore::DeterministicHertz(s) => s.output_gain,
            _ => unreachable!(),
        };
        let choke_sample = match &self.core {
            EngineCore::DeterministicHertz(s) => s.choke_sample,
            _ => None,
        };
        let dt = 1.0 / (sr as f64);
        let substeps = self.base_hertz_stick.substeps;
        let dt_sub = dt / (substeps as f64);
        let nyq_guard = 0.495 * (sr as f64);
        let m_tot = bank.mode_count();
        let ref_imp = bank.manifest.normalization.reference_impulse_scale;

        let mut active_indices = Vec::with_capacity(m_tot);
        let mut muted_above_nyquist = 0usize;
        let mut a0_re = Vec::with_capacity(m_tot);
        let mut a0_im = Vec::with_capacity(m_tot);
        let mut b0_re = Vec::with_capacity(m_tot);
        let mut b0_im = Vec::with_capacity(m_tot);
        let mut a_sub_re = Vec::with_capacity(m_tot);
        let mut a_sub_im = Vec::with_capacity(m_tot);
        let mut b_sub_re = Vec::with_capacity(m_tot);
        let mut b_sub_im = Vec::with_capacity(m_tot);
        let mut gam_re = Vec::with_capacity(m_tot);
        let mut gam_im = Vec::with_capacity(m_tot);
        let mut omega_0 = Vec::with_capacity(m_tot);
        let mut omega_d = Vec::with_capacity(m_tot);
        let mut sigma = Vec::with_capacity(m_tot);

        for k in 0..m_tot {
            let f = bank.frequencies_hz[k];
            if f >= nyq_guard {
                muted_above_nyquist += 1;
                continue;
            }
            let s = bank.decay_rates[k];
            let w0 = 2.0 * PI * f;
            let wd = (w0 * w0 - s * s).sqrt();
            let p_re = -s;
            let p_im = -wd;
            let denom = p_re * p_re + p_im * p_im;
            let r_exp = (-s * dt).exp();
            let ang = wd * dt;
            let ar = r_exp * ang.cos();
            let ai = -r_exp * ang.sin();
            let br = ((ar - 1.0) * p_re + ai * p_im) / denom;
            let bi = (ai * p_re - (ar - 1.0) * p_im) / denom;

            let r_sub = (-s * dt_sub).exp();
            let ang_sub = wd * dt_sub;
            let asr = r_sub * ang_sub.cos();
            let asi = -r_sub * ang_sub.sin();
            let bsr = ((asr - 1.0) * p_re + asi * p_im) / denom;
            let bsi = (asi * p_re - (asr - 1.0) * p_im) / denom;

            let rw = bank.radiation_weights[k];
            let ph = bank.initial_phases[k];
            let g0_re = rw;
            let g0_im = -rw * (s / wd);
            let gr = g0_re * ph.cos() - g0_im * ph.sin();
            let gi = g0_re * ph.sin() + g0_im * ph.cos();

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
            omega_0.push(w0);
            omega_d.push(wd);
            sigma.push(s);
        }

        let m_act = active_indices.len();
        let stoch = StochasticRuntime::new(
            self.stochastic_cfg.clone(),
            &bank,
            &active_indices,
            sr,
            &a0_re,
            &a0_im,
            &b0_re,
            &b0_im,
        )?;
        let sizzle = if self.sizzle_cfg.is_active() {
            Some(SizzleProcessor::new(
                self.sizzle_cfg.clone(),
                &bank,
                &active_indices,
                sr,
                self.stochastic_cfg.control_block_samples,
            )?)
        } else {
            None
        };

        self.core = EngineCore::Unified(Box::new(UnifiedEngineState {
            bank,
            sample_rate: sr,
            dt,
            output_gain,
            dry_mix: 0.0,
            ref_impulse_scale: ref_imp,
            choke_sample,
            choke_mult: (-38.0 * dt).exp(),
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
            sizzle,
            brush_params: None,
            brush_gestures: Vec::new(),
            brush_runtime: None,
            brush_micro_count: 0,
            brush_direct_rms_sq: 0.0,
            modal_rms_sq: 0.0,
            external_channels: Vec::new(),
        }));
        Ok(())
    }

    /// Schedule wire-brush gestures on this cymbal instance (composable with Sizzle & Stochastic!).
    pub fn schedule_brush_gestures(
        &mut self,
        params: BrushParams,
        gestures: &[BrushGesture],
    ) -> Result<()> {
        params.validate()?;
        for g in gestures {
            g.validate()?;
        }
        if matches!(self.core, EngineCore::FullSav(_)) {
            return Err(CymbaliumError::InvalidParameter(
                "brush excitation is not supported on quality 'full' SAV; use 'standard' or 'light'"
                    .into(),
            ));
        }
        self.promote_to_unified()?;

        let sr = self.sample_rate();
        let impacts = build_brush_micro_impacts(gestures, &params, sr);
        if let EngineCore::Unified(s) = &mut self.core {
            if s.brush_runtime.is_none() || s.brush_params.as_ref() != Some(&params) {
                s.brush_runtime = Some(BrushStreamingRuntime::new(
                    params.clone(),
                    sr,
                    s.active_indices.len(),
                    false,
                )?);
                s.brush_params = Some(params);
            }
            s.brush_gestures.extend(gestures.iter().cloned());
            s.brush_micro_count += impacts.len();

            for imp in impacts {
                let sp = s.bank.spatial_response(imp.radius_norm, imp.angle_rad);
                let mut audio_drive = Vec::with_capacity(s.active_indices.len());
                let mut drive_norm_sq = 0.0_f64;
                for &orig_k in &s.active_indices {
                    let drv = sp[orig_k] * s.bank.excitation_gains[orig_k];
                    audio_drive.push(drv);
                    drive_norm_sq += drv * drv;
                }
                let ev_idx = self.event_counter;
                self.event_counter += 1;
                s.queued.push(ScheduledStrike {
                    start_sample: imp.start_sample,
                    priority: 2,
                    event_index: ev_idx,
                    event: StrikeEvent {
                        time_s: (imp.start_sample as f64) / (sr as f64),
                        radius_norm: imp.radius_norm,
                        angle_rad: imp.angle_rad,
                        velocity: 0.0,
                        stick_hardness: 0.5,
                        position_name: None,
                    },
                    stick_params: self.base_hertz_stick.clone(),
                    is_hertz_contact: false,
                    pulse: imp.pulse,
                    audio_drive,
                    phi_si: Vec::new(),
                    drive_norm_sq,
                });
            }
            s.queued
                .sort_by_key(|q| (q.start_sample, q.priority, q.event_index));
        }
        Ok(())
    }

    /// Schedule an external PCM audio buffer driving `(cfg.radius_norm, cfg.angle_rad)`.
    ///
    /// Pure sample-buffer API (ZERO file I/O). Works seamlessly alongside built-in strikes,
    /// Sizzle, Stochastic DSP, AND `QualityTier::Full` Nonlinear SAV!
    pub fn schedule_external_channel(
        &mut self,
        cfg: &ExternalChannelConfig,
        raw_samples: &[f64],
    ) -> Result<()> {
        let sr = self.sample_rate();
        let processed = preprocess_external_samples(raw_samples, cfg, sr)?;
        if processed.is_empty() {
            return Ok(());
        }
        let start_sample = (cfg.start_time_s * (sr as f64)).round_ties_even() as u64;

        if matches!(
            self.core,
            EngineCore::LegacyLinear(_) | EngineCore::DeterministicHertz(_)
        ) {
            self.promote_to_unified()?;
        }

        match &mut self.core {
            EngineCore::Unified(s) => {
                let sp = s.bank.spatial_response(cfg.radius_norm, cfg.angle_rad);
                let mut audio_drive = Vec::with_capacity(s.active_indices.len());
                for &orig_k in &s.active_indices {
                    audio_drive.push(
                        sp[orig_k] * s.bank.excitation_gains[orig_k] * cfg.external_force_scale,
                    );
                }
                s.external_channels.push(ScheduledExternalChannel {
                    start_sample,
                    samples: processed,
                    audio_drive,
                    phi_si_coupled: Vec::new(),
                    force_scale: cfg.external_force_scale,
                });
            }
            EngineCore::FullSav(s) => {
                let sp = s.bank.spatial_response(cfg.radius_norm, cfg.angle_rad);
                let inv_sqrt_m = 1.0 / s.bank.manifest.geometry_material.shell_mass_kg.sqrt();
                let mut lin_drive = Vec::with_capacity(s.lin_orig_indices.len());
                for &orig_k in &s.lin_orig_indices {
                    lin_drive.push(
                        sp[orig_k] * s.bank.excitation_gains[orig_k] * cfg.external_force_scale,
                    );
                }
                let mut phi_si_coupled = Vec::with_capacity(s.sav.n_coupled());
                for &orig_k in s.sav.coupled_indices() {
                    phi_si_coupled.push(sp[orig_k] * inv_sqrt_m);
                }
                s.external_channels.push(ScheduledExternalChannel {
                    start_sample,
                    samples: processed,
                    audio_drive: lin_drive,
                    phi_si_coupled,
                    force_scale: cfg.external_force_scale,
                });
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Reset all modal, contact, stochastic, sizzle, brush, external, and SAV states to rest.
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
            EngineCore::Unified(s) => {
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
                if let Some(sz) = &mut s.sizzle {
                    sz.reset();
                }
                if let Some(br) = &mut s.brush_runtime {
                    br.reset();
                }
                s.brush_gestures.clear();
                s.brush_micro_count = 0;
                s.brush_direct_rms_sq = 0.0;
                s.modal_rms_sq = 0.0;
                s.external_channels.clear();
            }
            EngineCore::FullSav(s) => {
                s.z_track_re.fill(0.0);
                s.z_track_im.fill(0.0);
                s.z_track_clock_int = 0;
                s.sav.reset();
                s.lin_z_re.fill(0.0);
                s.lin_z_im.fill(0.0);
                s.lin_delay_ring.fill(0.0);
                s.lin_delay_head = 0;
                s.sample_clock = 0;
                s.queued.clear();
                s.active_pulses.clear();
                s.active_contact = None;
                s.external_channels.clear();
                s.diagnostics.clear();
            }
        }
    }

    /// Schedule a single Stick or Mallet strike event on the engine timeline.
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

        let adapted = if self.adapt_zones && self.mallet_params.is_none() {
            event.adapt_to_contract(&self.bank().manifest.normalization)
        } else {
            event.clone()
        };

        let (varied_ev, varied_stick) =
            if self.stochastic_cfg.enabled && self.mallet_params.is_none() {
                apply_strike_micro_variation(
                    &adapted,
                    event_index,
                    &self.base_hertz_stick,
                    &self.stochastic_cfg,
                )
            } else if let Some(mp) = &self.mallet_params {
                (
                    adapted.clone(),
                    mp.to_effective_hertz_params(adapted.stick_hardness),
                )
            } else {
                (adapted, self.base_hertz_stick.clone())
            };

        let sr = self.sample_rate();
        let start_sample = (varied_ev.time_s * (sr as f64)).round_ties_even() as u64;
        let inv_sqrt_m = 1.0 / self.bank().manifest.geometry_material.shell_mass_kg.sqrt();
        let ref_imp = self.bank().manifest.normalization.reference_impulse_scale;

        let spatial_full = if let Some(mp) = &self.mallet_params {
            mallet_patch_spatial_response(
                self.bank(),
                varied_ev.radius_norm,
                varied_ev.angle_rad,
                mp.contact_area_radius_norm,
                mp.contact_area_points,
            )
        } else {
            self.bank()
                .spatial_response(varied_ev.radius_norm, varied_ev.angle_rad)
        };

        let is_hertz = matches!(
            self.strike_model,
            StrikeModel::BidirectionalHertz | StrikeModel::MalletHertz
        );
        let pulse = match self.strike_model {
            StrikeModel::Unidirectional => {
                generate_strike_force(&varied_ev, sr, self.contact_time_ms_base)
            }
            StrikeModel::MalletSmoothPulse => {
                let mp = self
                    .mallet_params
                    .as_ref()
                    .expect("mallet params present for MalletSmoothPulse");
                generate_mallet_smooth_pulse(varied_ev.velocity, mp, sr, ref_imp)
            }
            StrikeModel::BidirectionalHertz | StrikeModel::MalletHertz => Vec::new(),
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
                    priority: 1,
                    event_index,
                    event: varied_ev,
                    stick_params: varied_stick,
                    is_hertz_contact: true,
                    pulse: Vec::new(),
                    audio_drive: Vec::new(),
                    phi_si,
                    drive_norm_sq: 0.0,
                });
                s.queued
                    .sort_by_key(|q| (q.start_sample, q.priority, q.event_index));
            }
            EngineCore::Unified(s) => {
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
                    priority: 1,
                    event_index,
                    event: varied_ev,
                    stick_params: varied_stick,
                    is_hertz_contact: is_hertz,
                    pulse,
                    audio_drive,
                    phi_si,
                    drive_norm_sq,
                });
                s.queued
                    .sort_by_key(|q| (q.start_sample, q.priority, q.event_index));
            }
            EngineCore::FullSav(s) => {
                let mut phi_si = Vec::with_capacity(s.all_active_indices.len());
                for &orig_k in &s.all_active_indices {
                    phi_si.push(spatial_full[orig_k] * inv_sqrt_m);
                }
                let mut lin_audio_drive = Vec::with_capacity(s.lin_orig_indices.len());
                for &orig_k in &s.lin_orig_indices {
                    lin_audio_drive.push(spatial_full[orig_k] * s.bank.excitation_gains[orig_k]);
                }
                s.queued.push(ScheduledStrike {
                    start_sample,
                    priority: 1,
                    event_index,
                    event: varied_ev,
                    stick_params: varied_stick,
                    is_hertz_contact: is_hertz,
                    pulse,
                    audio_drive: lin_audio_drive,
                    phi_si,
                    drive_norm_sq: 0.0,
                });
                s.queued
                    .sort_by_key(|q| (q.start_sample, q.priority, q.event_index));
            }
        }
        Ok(())
    }

    pub fn schedule_strikes(&mut self, events: &[StrikeEvent]) -> Result<()> {
        for ev in events {
            self.schedule_strike(ev)?;
        }
        Ok(())
    }

    /// Render the next `out.len()` samples into `out`, preserving all continuous state.
    pub fn render_block(&mut self, out: &mut [f64]) {
        match &mut self.core {
            EngineCore::LegacyLinear(e) => e.render_block(out),
            EngineCore::DeterministicHertz(s) => render_deterministic_hertz_block(s, out),
            EngineCore::Unified(s) => render_unified_block(s, out),
            EngineCore::FullSav(s) => render_full_sav_block(s, out),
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
        self.finalize_open_contacts();
        Ok(buf)
    }

    /// Finalize any still-open contact diagnostics at the end of an offline render.
    pub fn finalize_open_contacts(&mut self) {
        match &mut self.core {
            EngineCore::DeterministicHertz(s) => {
                if let Some(c) = s.active_contact.take() {
                    s.diagnostics.push(c.finalize(s.sample_rate));
                }
            }
            EngineCore::Unified(s) => {
                if let Some((c, _, _)) = s.active_contact.take() {
                    s.diagnostics.push(c.finalize(s.sample_rate));
                }
            }
            EngineCore::FullSav(s) => {
                if let Some((c, _, _)) = s.active_contact.take() {
                    s.diagnostics
                        .push(c.finalize(s.sample_rate * (s.sav.oversample() as u32)));
                }
            }
            EngineCore::LegacyLinear(_) => {}
        }
    }
}

fn build_full_sav_core(
    bank: ModeBank,
    nl_bank: NonlinearCouplingBank,
    stick: &HertzStickParams,
    config: &CymbalEngineConfig,
    output_gain: f64,
) -> Result<FullSavEngineState> {
    let sr = config.sample_rate;
    let dt = 1.0 / (sr as f64);
    let ov = nl_bank.manifest.oversample;
    let fs_int = (sr as f64) * (ov as f64);
    let dt_int = 1.0 / fs_int;
    let substeps_int = (stick.substeps / ov).max(2);
    let dt_sub = dt_int / (substeps_int as f64);

    let mut sav = SavNonlinearState::new(&bank, nl_bank, sr, config.sav_disable_damping)?;
    if let Some(g) = config.sav_relaxation_override {
        sav.set_relaxation_factor(g);
    }

    let nyq_guard = 0.495 * (sr as f64);
    let m_tot = bank.mode_count();
    let mut is_coupled = vec![false; m_tot];
    for &idx in sav.coupled_indices() {
        is_coupled[idx] = true;
    }

    let mut all_active_indices = Vec::with_capacity(m_tot);
    let mut orig_to_all = vec![usize::MAX; m_tot];
    let mut muted_above_nyquist = 0usize;

    let mut a_sub_re = Vec::with_capacity(m_tot);
    let mut a_sub_im = Vec::with_capacity(m_tot);
    let mut b_sub_re = Vec::with_capacity(m_tot);
    let mut b_sub_im = Vec::with_capacity(m_tot);
    let mut omega_d_all = Vec::with_capacity(m_tot);
    let mut sigma_all = Vec::with_capacity(m_tot);

    let mut lin_orig_indices = Vec::new();
    let mut lin_a_re = Vec::new();
    let mut lin_a_im = Vec::new();
    let mut lin_b_re = Vec::new();
    let mut lin_b_im = Vec::new();
    let mut lin_gam_re = Vec::new();
    let mut lin_gam_im = Vec::new();

    for k in 0..m_tot {
        let f = bank.frequencies_hz[k];
        if f >= nyq_guard && !is_coupled[k] {
            muted_above_nyquist += 1;
            continue;
        }
        let s = bank.decay_rates[k];
        let w0 = 2.0 * PI * f;
        let wd = (w0 * w0 - s * s).max(1e-6).sqrt();
        let p_re = -s;
        let p_im = -wd;
        let denom = p_re * p_re + p_im * p_im;

        let r_sub = (-s * dt_sub).exp();
        let ang_sub = wd * dt_sub;
        let asr = r_sub * ang_sub.cos();
        let asi = -r_sub * ang_sub.sin();
        let bsr = ((asr - 1.0) * p_re + asi * p_im) / denom;
        let bsi = (asi * p_re - (asr - 1.0) * p_im) / denom;

        let all_pos = all_active_indices.len();
        all_active_indices.push(k);
        orig_to_all[k] = all_pos;
        a_sub_re.push(asr);
        a_sub_im.push(asi);
        b_sub_re.push(bsr);
        b_sub_im.push(bsi);
        omega_d_all.push(wd);
        sigma_all.push(s);

        if !is_coupled[k] {
            let r_e = (-s * dt).exp();
            let ang = wd * dt;
            let ar = r_e * ang.cos();
            let ai = -r_e * ang.sin();
            let br = ((ar - 1.0) * p_re + ai * p_im) / denom;
            let bi = (ai * p_re - (ar - 1.0) * p_im) / denom;

            let rw = bank.radiation_weights[k];
            let ph = bank.initial_phases[k];
            let g0_re = rw;
            let g0_im = -rw * (s / wd);
            let gr = g0_re * ph.cos() - g0_im * ph.sin();
            let gi = g0_re * ph.sin() + g0_im * ph.cos();

            lin_orig_indices.push(k);
            lin_a_re.push(ar);
            lin_a_im.push(ai);
            lin_b_re.push(br);
            lin_b_im.push(bi);
            lin_gam_re.push(gr);
            lin_gam_im.push(gi);
        }
    }

    let mut coupled_pos_in_all = Vec::with_capacity(sav.n_coupled());
    for &orig_k in sav.coupled_indices() {
        coupled_pos_in_all.push(orig_to_all[orig_k]);
    }

    let m_all = all_active_indices.len();
    let m_lin = lin_orig_indices.len();
    let choke_sample = config
        .choke_time_s
        .map(|t| (t * (sr as f64)).round_ties_even() as u64);

    Ok(FullSavEngineState {
        bank,
        sample_rate: sr,
        output_gain,
        dry_mix: config.dry_mix,
        choke_sample,
        choke_mult: (-38.0 * dt).exp(),
        all_active_indices,
        muted_above_nyquist,
        substeps_int,
        a_sub_re,
        a_sub_im,
        b_sub_re,
        b_sub_im,
        omega_d_all,
        sigma_all,
        z_track_re: vec![0.0; m_all],
        z_track_im: vec![0.0; m_all],
        z_track_clock_int: 0,
        sav,
        coupled_pos_in_all,
        lin_orig_indices,
        lin_a_re,
        lin_a_im,
        lin_b_re,
        lin_b_im,
        lin_gam_re,
        lin_gam_im,
        lin_z_re: vec![0.0; m_lin],
        lin_z_im: vec![0.0; m_lin],
        lin_delay_ring: vec![0.0; if ov > 1 { 12 } else { 0 }],
        lin_delay_head: 0,
        sample_clock: 0,
        queued: Vec::new(),
        active_pulses: Vec::new(),
        active_contact: None,
        external_channels: Vec::new(),
        diagnostics: Vec::new(),
    })
}

fn render_deterministic_hertz_block(s: &mut DeterministicHertzState, out: &mut [f64]) {
    let m = s.z_si_re.len();
    let gain = s.output_gain;

    for slot in out.iter_mut() {
        let n = s.sample_clock;
        let choked = s.choke_sample.is_some_and(|c| n >= c);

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

fn render_unified_block(s: &mut UnifiedEngineState, out: &mut [f64]) {
    let m = s.z_re.len();
    let gain = s.output_gain;
    let sz_damp = s
        .sizzle
        .as_ref()
        .map_or(1.0, SizzleProcessor::passive_damp_mult_sample);

    for slot in out.iter_mut() {
        let n = s.sample_clock;
        let choked = s.choke_sample.is_some_and(|c| n >= c);

        // 1. Fixed internal control-quantum stochastic update
        s.stoch.maybe_update_quantum(
            choked,
            &mut s.z_re,
            &mut s.z_im,
            &s.omega_0,
            &s.omega_d,
            &s.sigma,
        );

        // 2. Activate scheduled strikes/mallets/brush micro-impacts in deterministic priority order
        while let Some(front) = s.queued.first() {
            if front.start_sample > n {
                break;
            }
            let strike = s.queued.remove(0);
            if strike.start_sample != n {
                continue;
            }
            if strike.priority == 1 {
                s.stoch.on_strike_onset(strike.event.velocity);
            }

            if strike.is_hertz_contact {
                if let Some((prev, _, _)) = s.active_contact.take() {
                    s.diagnostics.push(prev.finalize(s.sample_rate));
                }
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
            } else if !strike.pulse.is_empty() {
                s.active_pulses.push(strike);
            }
        }

        // 3. Advance modal state with passive sizzle damping & choke multiplier
        let cm = (if choked { s.choke_mult } else { 1.0 }) * sz_damp;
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

        // 4a. Unidirectional / Mallet SmoothPulse / Brush Micro-Impact pulses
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
                        if p.priority == 1 {
                            strike_e += f_n * f_n * p.drive_norm_sq;
                        }
                    }
                }
            }
            if strike_e > 0.0 {
                s.stoch.record_strike_energy(strike_e);
            }
            s.active_pulses
                .retain(|p| p.start_sample + (p.pulse.len() as u64) > n + 1);
        }

        // 4b. Active Bidirectional Hertz Stick/Mallet contact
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

        // 4c. External audio channels (priority 3, unidirectional generalized modal force)
        let mut dry_sum = 0.0_f64;
        if !s.external_channels.is_empty() {
            let (_, _, b_re, b_im) = s.stoch.active_poles();
            for ch in &s.external_channels {
                if n >= ch.start_sample {
                    let off = (n - ch.start_sample) as usize;
                    if off < ch.samples.len() {
                        let x_n = ch.samples[off];
                        if x_n != 0.0 {
                            dry_sum += x_n;
                            for k in 0..m {
                                let fk = x_n * ch.audio_drive[k];
                                s.z_re[k] += b_re[k] * fk;
                                s.z_im[k] += b_im[k] * fk;
                            }
                        }
                    }
                }
            }
        }

        // 4d. Continuous Wire-Brush fan friction + gated direct wire scrape
        let brush_direct = if let Some(br) = &mut s.brush_runtime {
            let (_, _, b_re, b_im) = s.stoch.active_poles();
            br.step_sample(
                n,
                choked,
                &s.brush_gestures,
                &s.bank,
                &s.active_indices,
                b_re,
                b_im,
                &mut s.z_re,
                &mut s.z_im,
            )
        } else {
            0.0
        };

        // 5. Mechanism A noise excitation + Mechanism E direct HF shimmer
        let stoch_direct =
            s.stoch
                .step_noise_excitation_and_shimmer(choked, &mut s.z_re, &mut s.z_im);

        // 6. Passive Sizzle add-on (re-excitation + gated metallic rattle)
        let sizzle_direct = if let Some(sz) = &mut s.sizzle {
            let (_, _, b_re, b_im) = s.stoch.active_poles();
            sz.step_sample(choked, &mut s.z_re, &mut s.z_im, b_re, b_im)
        } else {
            0.0
        };

        // 7. Readout & diagnostics
        let mut y_modal = 0.0_f64;
        for k in 0..m {
            y_modal += s.gam_re[k] * s.z_re[k] - s.gam_im[k] * s.z_im[k];
        }
        let modal_scaled = y_modal * gain;
        let stoch_scaled = stoch_direct * gain;
        let brush_scaled = brush_direct * gain;
        let sizzle_scaled = sizzle_direct * gain;

        s.stoch.record_output_energy(modal_scaled, stoch_scaled);
        if let Some(sz) = &mut s.sizzle {
            sz.record_output(modal_scaled, sizzle_scaled);
        }
        s.modal_rms_sq += modal_scaled * modal_scaled;
        s.brush_direct_rms_sq += brush_scaled * brush_scaled;

        *slot = modal_scaled + stoch_scaled + brush_scaled + sizzle_scaled + s.dry_mix * dry_sum;
        s.sample_clock = n + 1;
    }
}

fn render_full_sav_block(s: &mut FullSavEngineState, out: &mut [f64]) {
    let ov = s.sav.oversample();
    let n_nl = s.sav.n_coupled();
    let m_all = s.z_track_re.len();
    let m_lin = s.lin_z_re.len();
    let fs_int = s.sample_rate * (ov as u32);
    let dt_int = 1.0 / (fs_int as f64);
    let j_scale = s.sav.physical_impulse_scale();
    let gain = s.output_gain;

    let mut f_nl_buf = vec![0.0_f64; n_nl];
    let mut sav_ov_out = [0.0_f64; 8];

    for slot in out.iter_mut() {
        let n = s.sample_clock;
        let choked = s.choke_sample.is_some_and(|c| n >= c);
        let base_int = n * (ov as u64);

        // 1. Activate strikes scheduled at audio sample `n`
        while let Some(front) = s.queued.first() {
            if front.start_sample > n {
                break;
            }
            let strike = s.queued.remove(0);
            if strike.start_sample != n {
                continue;
            }
            if strike.is_hertz_contact {
                if let Some((prev, _, _)) = s.active_contact.take() {
                    s.diagnostics.push(prev.finalize(fs_int));
                }
                if base_int > s.z_track_clock_int {
                    let dt_jump = ((base_int - s.z_track_clock_int) as f64) * dt_int;
                    for k in 0..m_all {
                        let r = (-s.sigma_all[k] * dt_jump).exp();
                        let ang = s.omega_d_all[k] * dt_jump;
                        let er = r * ang.cos();
                        let ei = -r * ang.sin();
                        let zr = s.z_track_re[k];
                        let zi = s.z_track_im[k];
                        s.z_track_re[k] = er * zr - ei * zi;
                        s.z_track_im[k] = er * zi + ei * zr;
                    }
                    s.z_track_clock_int = base_int;
                }
                let mut sp = strike.stick_params;
                sp.substeps = s.substeps_int;
                let mut phi_si_coupled = Vec::with_capacity(n_nl);
                for &pos in &s.coupled_pos_in_all {
                    phi_si_coupled.push(strike.phi_si[pos]);
                }
                let contact = ActiveHertzContact::begin(
                    strike.event_index,
                    &strike.event,
                    &sp,
                    base_int,
                    fs_int,
                    strike.phi_si,
                    &s.b_sub_re,
                    &s.b_sub_im,
                    &s.z_track_re,
                    &s.z_track_im,
                    &s.sigma_all,
                    &s.omega_d_all,
                );
                s.active_contact = Some((contact, phi_si_coupled, strike.audio_drive));
            } else if !strike.pulse.is_empty() {
                s.active_pulses.push(strike);
            }
        }

        // 2. Step oversampled SAV (`ov` internal steps per 48 kHz audio sample)
        let mut hertz_f_sum_48 = 0.0_f64;
        let mut hertz_lin_drive_opt: Option<Vec<f64>> = None;

        for (sub_i, sav_slot) in sav_ov_out.iter_mut().enumerate().take(ov) {
            let n_int = base_int + (sub_i as u64);
            f_nl_buf.fill(0.0);

            // (a) Active Bidirectional Hertz contact at oversampled rate `fs_int`
            if let Some((contact, phi_si_c, lin_drv)) = &mut s.active_contact {
                let (f_n_si, separated) = contact.step_sample(
                    n_int,
                    &s.a_sub_re,
                    &s.a_sub_im,
                    &mut s.z_track_re,
                    &mut s.z_track_im,
                    &s.sigma_all,
                    &s.omega_d_all,
                );
                s.z_track_clock_int = n_int + 1;
                if f_n_si != 0.0 {
                    for k in 0..n_nl {
                        f_nl_buf[k] += f_n_si * phi_si_c[k];
                    }
                    hertz_f_sum_48 += f_n_si;
                    if hertz_lin_drive_opt.is_none() {
                        hertz_lin_drive_opt = Some(lin_drv.clone());
                    }
                }
                if separated {
                    if let Some((done, _, _)) = s.active_contact.take() {
                        s.diagnostics.push(done.finalize(fs_int));
                    }
                }
            }

            // (b) Unidirectional / Mallet pulses into SAV SI force
            for p in &s.active_pulses {
                let off = (n - p.start_sample) as usize;
                if off < p.pulse.len() {
                    let f_si = p.pulse[off] * j_scale;
                    if f_si != 0.0 {
                        for (k, &pos) in s.coupled_pos_in_all.iter().enumerate() {
                            f_nl_buf[k] += f_si * p.phi_si[pos];
                        }
                    }
                }
            }

            // (c) External audio channels into SAV SI force
            for ch in &s.external_channels {
                if n >= ch.start_sample {
                    let off = (n - ch.start_sample) as usize;
                    if off < ch.samples.len() {
                        let f_si = ch.samples[off] * ch.force_scale * j_scale;
                        if f_si != 0.0 {
                            for (dst, &phi_k) in f_nl_buf.iter_mut().zip(&ch.phi_si_coupled) {
                                *dst += f_si * phi_k;
                            }
                        }
                    }
                }
            }

            *sav_slot = s.sav.step_internal(&f_nl_buf);
        }

        let sav_audio = s.sav.decimate_output(&sav_ov_out[..ov]);

        // 3. Advance remaining linear modes at 48 kHz audio rate
        let cm = if choked { s.choke_mult } else { 1.0 };
        for k in 0..m_lin {
            let zr = s.lin_z_re[k];
            let zi = s.lin_z_im[k];
            let ar = s.lin_a_re[k] * cm;
            let ai = s.lin_a_im[k] * cm;
            s.lin_z_re[k] = ar * zr - ai * zi;
            s.lin_z_im[k] = ar * zi + ai * zr;
        }

        if let Some(lin_drv) = hertz_lin_drive_opt {
            let f_48 = (hertz_f_sum_48 / (ov as f64)) / j_scale;
            if f_48 != 0.0 {
                for (k, &drv_k) in lin_drv.iter().enumerate().take(m_lin) {
                    let fk = f_48 * drv_k;
                    s.lin_z_re[k] += s.lin_b_re[k] * fk;
                    s.lin_z_im[k] += s.lin_b_im[k] * fk;
                }
            }
        }

        if !s.active_pulses.is_empty() {
            for p in &s.active_pulses {
                let off = (n - p.start_sample) as usize;
                if off < p.pulse.len() {
                    let f_n = p.pulse[off];
                    if f_n != 0.0 {
                        for k in 0..m_lin {
                            let fk = f_n * p.audio_drive[k];
                            s.lin_z_re[k] += s.lin_b_re[k] * fk;
                            s.lin_z_im[k] += s.lin_b_im[k] * fk;
                        }
                    }
                }
            }
            s.active_pulses
                .retain(|p| p.start_sample + (p.pulse.len() as u64) > n + 1);
        }

        let mut dry_sum = 0.0_f64;
        for ch in &s.external_channels {
            if n >= ch.start_sample {
                let off = (n - ch.start_sample) as usize;
                if off < ch.samples.len() {
                    let x_n = ch.samples[off];
                    if x_n != 0.0 {
                        dry_sum += x_n;
                        for k in 0..m_lin {
                            let fk = x_n * ch.audio_drive[k];
                            s.lin_z_re[k] += s.lin_b_re[k] * fk;
                            s.lin_z_im[k] += s.lin_b_im[k] * fk;
                        }
                    }
                }
            }
        }

        let mut lin_audio = 0.0_f64;
        for k in 0..m_lin {
            lin_audio += s.lin_gam_re[k] * s.lin_z_re[k] - s.lin_gam_im[k] * s.lin_z_im[k];
        }
        let lin_aligned = if !s.lin_delay_ring.is_empty() {
            let delayed = s.lin_delay_ring[s.lin_delay_head];
            s.lin_delay_ring[s.lin_delay_head] = lin_audio;
            s.lin_delay_head = (s.lin_delay_head + 1) % s.lin_delay_ring.len();
            delayed
        } else {
            lin_audio
        };

        *slot = (sav_audio + lin_aligned) * gain + s.dry_mix * dry_sum;
        s.sample_clock = n + 1;
    }
}
