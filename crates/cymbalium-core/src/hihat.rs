//! Dual-Shell Physical Hi-Hat Engine with Improved CY5.5 Pedal Chick & Open Shimmer.
//!
//! Faithfully ports `cymbal_lab.hihat` in `f64` scalar precision with strict
//! block-size invariance:
//! - Independent Top & Bottom modal state vectors (`z_top`, `z_bot`, 256 modes each)
//! - Loaded from TWO standard `CMYM` v1 manifests referenced by a Hi-Hat Preset JSON
//! - Internal `oversample = 2` (96 kHz at 48 kHz audio rate) + streaming Kaiser FIR `StreamingDecimator`
//! - Time-series pedal trajectory (`PedalControlPoint { time_s, gap_mm }`)
//! - 6-point circumferential unilateral compression-only Hertz rim collisions with realistic
//!   tilter offset (Newton's 3rd law: `+F_rim` on Top, `-F_rim` on Bottom)
//! - Unilateral compression-only Hertz stick impact on Top cymbal
//! - Gap-dependent clamping friction & approximate squeeze-film air-cavity damping
//! - **Improved CY5.5 Pedal Chick** (`pedal_chick_character > 0.0`): progressive ~22 ms tilted-rim
//!   kiss + 6-point staggered half-sine micro-seat pulses + HF metallic scrape + low-mid (170–760 Hz)
//!   air-cushion thump + HF (6.8–17.5 kHz) air-escape 'tsss-CHK' + 220 ms clamping damping relaxation
//! - **Legacy CY5 Pedal Chick** (`pedal_chick_character == 0.0`): preserved for backward compatibility
//! - Optional `open_shimmer` (Givens mode diffusion + gated HF shimmer when `g > 5 mm`)
//! - Optional Choke silencing and Brush-on-Hi-Hat support in the same instrument instance!

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use crate::error::{CymbaliumError, Result};
use crate::exciters::{
    build_brush_micro_impacts, BrushGesture, BrushParams, BrushStreamingRuntime,
};
use crate::filter::{butter_bandpass_sos, SosFilter, StreamingDecimator};
use crate::hertz::{stick_stiffness_for_hardness, HertzStickParams};
use crate::json::{parse_json, JsonValue};
use crate::kernels::{
    dot_chunked_f32, dot_chunked_f64, flush_subnormals_f32, modal_step_readout_f32, ComputeBackend,
};
use crate::mode_bank::ModeBank;
use crate::prng::{
    event_uniform_signed, Xoshiro256PlusPlus, DOMAIN_HIHAT_CHICK, DOMAIN_HIHAT_OPEN_SHIM,
};
use crate::strike::StrikeEvent;

/// Piecewise-linear Hi-Hat pedal opening control point.
///
/// - `gap_mm < 0.0`: tightly closed with preload (e.g. `-0.18 mm`)
/// - `0.3 .. 0.9 mm`: half-open sizzle / buzz zone
/// - `10.0 .. 18.0 mm`: wide open
#[derive(Debug, Clone, PartialEq)]
pub struct PedalControlPoint {
    pub time_s: f64,
    pub gap_mm: f64,
}

impl PedalControlPoint {
    pub fn new(time_s: f64, gap_mm: f64) -> Result<Self> {
        if !time_s.is_finite() || time_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "pedal time_s must be finite and >= 0, got {time_s}"
            )));
        }
        if !gap_mm.is_finite() || !(-5.0..=100.0).contains(&gap_mm) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "pedal gap_mm must be finite and in [-5.0, 100.0], got {gap_mm}"
            )));
        }
        Ok(Self { time_s, gap_mm })
    }

    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        let time_s = obj.req_f64("time_s")?;
        let gap_mm = obj.req_f64("gap_mm")?;
        Self::new(time_s, gap_mm)
    }
}

/// Physical parameters for the 14-inch Dual-Shell Hi-Hat pair & inter-cymbal rim contact.
#[derive(Debug, Clone, PartialEq)]
pub struct HiHatPairParams {
    pub oversample: usize,
    pub num_rim_points: usize,
    pub rim_radius_norm: f64,
    pub rim_tilt_mm: f64,
    pub rim_stiffness_k_hh: f64,
    pub rim_damping_coeff: f64,
    pub closed_extra_damping_1_s: f64,
    pub closed_gap_scale_mm: f64,
    pub air_cavity_damping_1_s: f64,
    pub air_cavity_gap_mm: f64,
    pub pedal_chick_coupling: f64,
    pub hertz_stick: HertzStickParams,
    pub top_radiation_gain: f64,
    pub bottom_radiation_gain: f64,
    pub output_gain: f64,
    /// CY5.5 default improved Pedal Chick character (`0.0` = legacy CY5, `1.0` = improved CY5.5).
    pub default_pedal_chick_character: f64,
    /// CY5.5 default open shimmer (`0.0` = off, `0.45` = subtle open ring diffusion & HF shimmer).
    pub default_open_shimmer: f64,
}

impl Default for HiHatPairParams {
    fn default() -> Self {
        Self {
            oversample: 2,
            num_rim_points: 6,
            rim_radius_norm: 0.96,
            rim_tilt_mm: 0.14,
            rim_stiffness_k_hh: 3.5e7,
            rim_damping_coeff: 0.08,
            closed_extra_damping_1_s: 42.0,
            closed_gap_scale_mm: 0.35,
            air_cavity_damping_1_s: 4.5,
            air_cavity_gap_mm: 2.0,
            pedal_chick_coupling: 0.45,
            hertz_stick: HertzStickParams {
                stick_mass_kg: 0.017,
                contact_stiffness_base: 1.1e8,
                restitution_coeff: 0.62,
                max_impact_velocity_m_s: 5.2,
                velocity_exponent: 1.18,
                substeps: 2,
                max_contact_window_ms: 6.0,
                clearance_m: 2.0e-4,
            },
            top_radiation_gain: 1.0,
            bottom_radiation_gain: 0.72,
            output_gain: 5.5,
            default_pedal_chick_character: 1.0,
            default_open_shimmer: 0.0,
        }
    }
}

impl HiHatPairParams {
    pub fn validate(&self) -> Result<()> {
        if !(1..=4).contains(&self.oversample) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "hihat oversample must be in 1..=4, got {}",
                self.oversample
            )));
        }
        if !(1..=16).contains(&self.num_rim_points) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "hihat num_rim_points must be in 1..=16, got {}",
                self.num_rim_points
            )));
        }
        if !self.rim_radius_norm.is_finite() || !(0.5..=1.0).contains(&self.rim_radius_norm) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "hihat rim_radius_norm must be in [0.5, 1.0], got {}",
                self.rim_radius_norm
            )));
        }
        if !self.rim_stiffness_k_hh.is_finite() || self.rim_stiffness_k_hh <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "hihat rim_stiffness_k_hh must be finite and > 0".into(),
            ));
        }
        if !self.output_gain.is_finite() || self.output_gain <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "hihat output_gain must be finite and > 0".into(),
            ));
        }
        self.hertz_stick.validate()?;
        Ok(())
    }

    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        let mut p = Self::default();
        if obj.as_object().is_none() {
            return Err(CymbaliumError::Json(
                "hihat params must be a JSON object".into(),
            ));
        }
        if let Some(v) = obj.opt_u64("oversample")? {
            p.oversample = v as usize;
        }
        if let Some(v) = obj.opt_u64("num_rim_points")? {
            p.num_rim_points = v as usize;
        }
        if let Some(v) = obj.opt_f64("rim_radius_norm")? {
            p.rim_radius_norm = v;
        }
        if let Some(v) = obj.opt_f64("rim_tilt_mm")? {
            p.rim_tilt_mm = v;
        }
        if let Some(v) = obj.opt_f64("rim_stiffness_k_hh")? {
            p.rim_stiffness_k_hh = v;
        }
        if let Some(v) = obj.opt_f64("rim_damping_coeff")? {
            p.rim_damping_coeff = v;
        }
        if let Some(v) = obj.opt_f64("closed_extra_damping_1_s")? {
            p.closed_extra_damping_1_s = v;
        }
        if let Some(v) = obj.opt_f64("closed_gap_scale_mm")? {
            p.closed_gap_scale_mm = v;
        }
        if let Some(v) = obj.opt_f64("air_cavity_damping_1_s")? {
            p.air_cavity_damping_1_s = v;
        }
        if let Some(v) = obj.opt_f64("air_cavity_gap_mm")? {
            p.air_cavity_gap_mm = v;
        }
        if let Some(v) = obj.opt_f64("pedal_chick_coupling")? {
            p.pedal_chick_coupling = v;
        }
        if let Some(hobj) = obj.get("hertz_stick") {
            p.hertz_stick = HertzStickParams::from_json(hobj)?;
        }
        if let Some(v) = obj.opt_f64("top_radiation_gain")? {
            p.top_radiation_gain = v;
        }
        if let Some(v) = obj.opt_f64("bottom_radiation_gain")? {
            p.bottom_radiation_gain = v;
        }
        if let Some(v) = obj.opt_f64("output_gain")? {
            p.output_gain = v;
        }
        if let Some(v) = obj.opt_f64("default_pedal_chick_character")? {
            p.default_pedal_chick_character = v;
        }
        if let Some(v) = obj.opt_f64("default_open_shimmer")? {
            p.default_open_shimmer = v;
        }
        p.validate()?;
        Ok(p)
    }
}

/// Loaded Dual-Shell Hi-Hat preset referencing two standard `CMYM` v1 mode manifests.
#[derive(Debug, Clone)]
pub struct HiHatPreset {
    pub preset_id: String,
    pub display_name: String,
    pub description: String,
    pub top_bank: ModeBank,
    pub bottom_bank: ModeBank,
    pub params: HiHatPairParams,
}

impl HiHatPreset {
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let root = parse_json(&text)?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

        let top_rel = root.req_str("top_mode_manifest")?;
        let bot_rel = root.req_str("bottom_mode_manifest")?;
        let top_bank = ModeBank::load_manifest_file(&base_dir.join(top_rel))?;
        let bottom_bank = ModeBank::load_manifest_file(&base_dir.join(bot_rel))?;

        let params = if let Some(pobj) = root.get("hihat_params") {
            HiHatPairParams::from_json(pobj)?
        } else {
            HiHatPairParams::default()
        };

        Ok(Self {
            preset_id: root.req_str("preset_id")?,
            display_name: root.req_str("display_name")?,
            description: root
                .opt_str("description")?
                .unwrap_or("Dual-Shell 14\" Hi-Hat")
                .to_owned(),
            top_bank,
            bottom_bank,
            params,
        })
    }

    /// Load a Dual-Shell Hi-Hat preset purely from in-memory JSON & binary slices (zero filesystem I/O, WASM-ready!).
    pub fn from_memory(
        preset_json: &str,
        top_manifest_json: &str,
        top_bin: &[u8],
        bottom_manifest_json: &str,
        bottom_bin: &[u8],
    ) -> Result<Self> {
        let root = parse_json(preset_json)?;
        let top_bank = ModeBank::from_manifest_json_and_bytes(top_manifest_json, top_bin)?;
        let bottom_bank = ModeBank::from_manifest_json_and_bytes(bottom_manifest_json, bottom_bin)?;
        let params = if let Some(pobj) = root.get("hihat_params") {
            HiHatPairParams::from_json(pobj)?
        } else {
            HiHatPairParams::default()
        };
        Ok(Self {
            preset_id: root.req_str("preset_id")?,
            display_name: root.req_str("display_name")?,
            description: root
                .opt_str("description")?
                .unwrap_or("Dual-Shell 14\" Hi-Hat")
                .to_owned(),
            top_bank,
            bottom_bank,
            params,
        })
    }

    /// Load a compile-time embedded Hi-Hat preset whose bytes are covered by an outer module SHA-256.
    pub fn from_memory_embedded(
        preset_json: &str,
        top_manifest_json: &str,
        top_bin: &[u8],
        bottom_manifest_json: &str,
        bottom_bin: &[u8],
    ) -> Result<Self> {
        let root = parse_json(preset_json)?;
        let top_bank = ModeBank::from_manifest_json_and_bytes_embedded(top_manifest_json, top_bin)?;
        let bottom_bank =
            ModeBank::from_manifest_json_and_bytes_embedded(bottom_manifest_json, bottom_bin)?;
        let params = if let Some(pobj) = root.get("hihat_params") {
            HiHatPairParams::from_json(pobj)?
        } else {
            HiHatPairParams::default()
        };
        Ok(Self {
            preset_id: root.req_str("preset_id")?,
            display_name: root.req_str("display_name")?,
            description: root
                .opt_str("description")?
                .unwrap_or("Dual-Shell 14\" Hi-Hat")
                .to_owned(),
            top_bank,
            bottom_bank,
            params,
        })
    }

    /// Approximate total in-memory footprint of both Hi-Hat mode banks [bytes].
    pub fn mode_banks_memory_bytes(&self) -> usize {
        self.top_bank.memory_bytes() + self.bottom_bank.memory_bytes()
    }
}

/// Runtime configuration for `HiHatEngine`.
#[derive(Debug, Clone)]
pub struct HiHatConfig {
    pub sample_rate: u32,
    /// `0.0` = legacy CY5 single-spike chick; `(0.0..=1.2]` = improved CY5.5 progressive chick.
    pub pedal_chick_character: f64,
    /// `(0.0..=1.0]` = subtle energy-conserving mode diffusion + HF shimmer on wide-open ring.
    pub open_shimmer: f64,
    pub chick_seed: u64,
    pub choke_time_s: Option<f64>,
    pub output_gain_override: Option<f64>,
    /// Explicit arithmetic backend (`F64Reference`, `F64Optimized`, or `F32`).
    pub backend: ComputeBackend,
}

impl HiHatConfig {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            pedal_chick_character: 1.0,
            open_shimmer: 0.0,
            chick_seed: 5510,
            choke_time_s: None,
            output_gain_override: None,
            backend: ComputeBackend::F64Reference,
        }
    }

    pub fn with_backend(mut self, backend: ComputeBackend) -> Self {
        self.backend = backend;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if !(8_000..=384_000).contains(&self.sample_rate) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "hihat sample_rate {} out of range 8000..=384000",
                self.sample_rate
            )));
        }
        if !self.pedal_chick_character.is_finite()
            || !(0.0..=1.2).contains(&self.pedal_chick_character)
        {
            return Err(CymbaliumError::InvalidParameter(format!(
                "pedal_chick_character must be in [0.0, 1.2], got {}",
                self.pedal_chick_character
            )));
        }
        if !self.open_shimmer.is_finite() || !(0.0..=1.2).contains(&self.open_shimmer) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "open_shimmer must be in [0.0, 1.2], got {}",
                self.open_shimmer
            )));
        }
        if let Some(tc) = self.choke_time_s {
            if !tc.is_finite() || tc < 0.0 {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "hihat choke_time_s must be finite and >= 0, got {tc}"
                )));
            }
        }
        Ok(())
    }
}

/// Physical and acoustic diagnostics emitted by `HiHatEngine`.
#[derive(Debug, Clone, Default)]
pub struct HiHatDiagnostics {
    pub min_stick_force_n: f64,
    pub min_rim_force_n: f64,
    pub peak_stick_force_n: f64,
    pub peak_rim_force_n: f64,
    pub total_rim_impacts: usize,
    pub chick_events_detected: usize,
    pub pedal_chick_character: f64,
    pub total_rim_impulse_ns: f64,
    pub total_stick_impulse_ns: f64,
}

#[derive(Debug, Clone)]
struct PlateModalBasis {
    active_indices: Vec<usize>,
    a_re: Vec<f64>,
    a_im: Vec<f64>,
    b_re: Vec<f64>,
    b_im: Vec<f64>,
    g_re: Vec<f64>,
    g_im: Vec<f64>,
    inv_wd: Vec<f64>,
    s_over_wd: Vec<f64>,
    hi_mask: Vec<bool>,
    inv_sqrt_m: f64,
}

impl PlateModalBasis {
    fn build(bank: &ModeBank, fs_int: f64, rad_gain: f64) -> Self {
        let dt = 1.0 / fs_int;
        let nyq_guard = 0.495 * fs_int;
        let m_tot = bank.mode_count();
        let mass = bank.manifest.geometry_material.shell_mass_kg;
        let sqrt_m = mass.sqrt();
        let inv_sqrt_m = 1.0 / sqrt_m;
        let ref_imp = 0.10_f64;

        let mut active_indices = Vec::with_capacity(m_tot);
        let mut a_re = Vec::with_capacity(m_tot);
        let mut a_im = Vec::with_capacity(m_tot);
        let mut b_re = Vec::with_capacity(m_tot);
        let mut b_im = Vec::with_capacity(m_tot);
        let mut g_re = Vec::with_capacity(m_tot);
        let mut g_im = Vec::with_capacity(m_tot);
        let mut inv_wd = Vec::with_capacity(m_tot);
        let mut s_over_wd = Vec::with_capacity(m_tot);
        let mut hi_mask = Vec::with_capacity(m_tot);

        for k in 0..m_tot {
            let f = bank.frequencies_hz[k];
            if f >= nyq_guard {
                continue;
            }
            let s = bank.decay_rates[k];
            let w0 = 2.0 * PI * f;
            let wd = (w0 * w0 - s * s).max(1e-6).sqrt();
            let p_re = -s;
            let p_im = -wd;
            let denom = p_re * p_re + p_im * p_im;
            let r_exp = (-s * dt).exp();
            let ang = wd * dt;
            let ar = r_exp * ang.cos();
            let ai = -r_exp * ang.sin();
            let br = ((ar - 1.0) * p_re + ai * p_im) / denom;
            let bi = (ai * p_re - (ar - 1.0) * p_im) / denom;

            let s2a = (bank.excitation_gains[k] * sqrt_m) / ref_imp;
            let rw = rad_gain * bank.radiation_weights[k] * s2a;
            let ph = bank.initial_phases[k];
            let g0_re = rw;
            let g0_im = -rw * (s / wd);
            let gr = g0_re * ph.cos() - g0_im * ph.sin();
            let gi = g0_re * ph.sin() + g0_im * ph.cos();

            active_indices.push(k);
            a_re.push(ar);
            a_im.push(ai);
            b_re.push(br);
            b_im.push(bi);
            g_re.push(gr);
            g_im.push(gi);
            inv_wd.push(1.0 / wd);
            s_over_wd.push(s / wd);
            hi_mask.push(f >= 4500.0);
        }

        Self {
            active_indices,
            a_re,
            a_im,
            b_re,
            b_im,
            g_re,
            g_im,
            inv_wd,
            s_over_wd,
            hi_mask,
            inv_sqrt_m,
        }
    }

    fn spatial_si(&self, bank: &ModeBank, r: f64, theta: f64) -> Vec<f64> {
        let full = bank.spatial_response(r, theta);
        let mut out = Vec::with_capacity(self.active_indices.len());
        for &k in &self.active_indices {
            out.push(full[k] * self.inv_sqrt_m);
        }
        out
    }

    fn len(&self) -> usize {
        self.active_indices.len()
    }
}

/// Streaming active CY5.5 progressive Pedal Chick event (0 lookahead, block-size invariant!).
#[derive(Debug, Clone)]
struct ActivePedalChick {
    elapsed_steps: usize,
    exciter_len_steps: usize,
    relax_len_steps: usize,
    vel_scale: f64,
    char_amt: f64,
    rim_hit_times_s: Vec<f64>,
}

/// Active stick-on-Top unilateral Hertz contact state.
#[derive(Debug, Clone)]
struct HiHatStickState {
    x_s: f64,
    v_s: f64,
    k_h: f64,
    mu_h: f64,
    phi_stick: Vec<f64>,
    touched: bool,
    steps_left: usize,
}

/// Scheduled stick event on internal Hi-Hat oversampled timeline.
#[derive(Debug, Clone)]
struct QueuedHiHatStick {
    start_step: u64,
    event_index: usize,
    event: StrikeEvent,
}

/// Active Brush micro-bristle impact on Hi-Hat (48 kHz audio-rate brush path).
#[derive(Debug, Clone)]
struct QueuedHiHatBrushImpact {
    start_sample: u64,
    pulse: Vec<f64>,
    drv_top: Vec<f64>,
    drv_bot: Vec<f64>,
}

/// Optional Brush-on-Hi-Hat audio-rate state (reuses Top/Bottom modal banks & pedal trajectory).
#[derive(Debug, Clone)]
struct HiHatBrushState {
    params: BrushParams,
    gestures: Vec<BrushGesture>,
    impacts: Vec<QueuedHiHatBrushImpact>,
    runtime: BrushStreamingRuntime,
    // 48 kHz audio-unit poles for Top & Bottom (matches `exciters.render_brush_hihat`)
    a_t_re: Vec<f64>,
    a_t_im: Vec<f64>,
    b_t_re: Vec<f64>,
    b_t_im: Vec<f64>,
    g_t_re: Vec<f64>,
    g_t_im: Vec<f64>,
    a_b_re: Vec<f64>,
    a_b_im: Vec<f64>,
    b_b_re: Vec<f64>,
    b_b_im: Vec<f64>,
    g_b_re: Vec<f64>,
    g_b_im: Vec<f64>,
    zt_re: Vec<f64>,
    zt_im: Vec<f64>,
    zb_re: Vec<f64>,
    zb_im: Vec<f64>,
    rng_sz: Xoshiro256PlusPlus,
    sos_sz: SosFilter,
    sos_sz_scale: f64,
    sample_clock: u64,
}

/// Stateful Dual-Shell 14" Hi-Hat Synthesizer Engine (CY6c).
#[derive(Debug, Clone)]
pub struct HiHatEngine {
    top_bank: ModeBank,
    bot_bank: ModeBank,
    params: HiHatPairParams,
    cfg: HiHatConfig,
    output_gain: f64,
    fs_int: f64,
    dt: f64,

    top_basis: PlateModalBasis,
    bot_basis: PlateModalBasis,

    // Precomputed Nc-point circumferential rim spatial matrices (Nc x M)
    phi_rim_t: Vec<Vec<f64>>,
    phi_rim_b: Vec<Vec<f64>>,
    rim_tilt_offset: Vec<f64>,

    // Continuous dual-shell modal states (SI units, f64)
    zt_re: Vec<f64>,
    zt_im: Vec<f64>,
    zb_re: Vec<f64>,
    zb_im: Vec<f64>,

    // Preallocated scratch buffers (zero per-step heap allocations in optimized/f32 paths!)
    qt_buf: Vec<f64>,
    vt_buf: Vec<f64>,
    qb_buf: Vec<f64>,
    vb_buf: Vec<f64>,
    drive_t_buf: Vec<f64>,
    drive_b_buf: Vec<f64>,

    // Optional f32 modal state & basis buffers (populated when `cfg.backend == ComputeBackend::F32`)
    a_t_re_f32: Vec<f32>,
    a_t_im_f32: Vec<f32>,
    b_t_re_f32: Vec<f32>,
    b_t_im_f32: Vec<f32>,
    g_t_re_f32: Vec<f32>,
    g_t_im_f32: Vec<f32>,
    inv_wd_t_f32: Vec<f32>,
    s_over_wd_t_f32: Vec<f32>,
    a_b_re_f32: Vec<f32>,
    a_b_im_f32: Vec<f32>,
    b_b_re_f32: Vec<f32>,
    b_b_im_f32: Vec<f32>,
    g_b_re_f32: Vec<f32>,
    g_b_im_f32: Vec<f32>,
    inv_wd_b_f32: Vec<f32>,
    s_over_wd_b_f32: Vec<f32>,
    phi_rim_t_f32: Vec<Vec<f32>>,
    phi_rim_b_f32: Vec<Vec<f32>>,
    zt_re_f32: Vec<f32>,
    zt_im_f32: Vec<f32>,
    zb_re_f32: Vec<f32>,
    zb_im_f32: Vec<f32>,
    qt_buf_f32: Vec<f32>,
    vt_buf_f32: Vec<f32>,
    qb_buf_f32: Vec<f32>,
    vb_buf_f32: Vec<f32>,
    drive_t_f32: Vec<f32>,
    drive_b_f32: Vec<f32>,

    // Pedal trajectory & dynamic state
    pedal_points: Vec<PedalControlPoint>,
    prev_gap_m: f64,
    rim_in_contact: Vec<bool>,
    legacy_chick_triggered: bool,
    cy55_chick_armed: bool,
    active_chicks: Vec<ActivePedalChick>,
    chick_event_counter: u64,

    // Streaming Pedal Chick filters & PRNG (strictly block-size invariant!)
    rng_chick: Xoshiro256PlusPlus,
    sos_hf: SosFilter,
    sos_hf_scale: f64,
    sos_lo: SosFilter,
    sos_lo_scale: f64,
    sos_air: SosFilter,
    sos_air_scale: f64,

    // Streaming Open Shimmer filter & PRNG
    rng_open: Xoshiro256PlusPlus,
    sos_open: SosFilter,
    sos_open_scale: f64,

    // Stick state & event queue
    queued_sticks: Vec<QueuedHiHatStick>,
    event_counter: usize,
    active_stick: Option<HiHatStickState>,

    // External per-step additive modal forces (e.g. from Brush-on-Hi-Hat or External Audio)
    brush_state: Option<Box<HiHatBrushState>>,
    choke_step: Option<u64>,
    choke_decay_mult: f64,
    int_clock: u64,
    decimator: StreamingDecimator,
    diag: HiHatDiagnostics,
}

impl HiHatEngine {
    pub fn new(preset: &HiHatPreset, cfg: HiHatConfig) -> Result<Self> {
        cfg.validate()?;
        preset.params.validate()?;
        preset.top_bank.validate()?;
        preset.bottom_bank.validate()?;

        let ov = preset.params.oversample;
        let fs_int = (cfg.sample_rate as f64) * (ov as f64);
        let dt = 1.0 / fs_int;
        let nyq_int = 0.5 * fs_int;

        let output_gain = cfg
            .output_gain_override
            .unwrap_or(preset.params.output_gain);
        if !output_gain.is_finite() || output_gain <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "hihat output_gain must be finite and > 0, got {output_gain}"
            )));
        }

        let top_basis =
            PlateModalBasis::build(&preset.top_bank, fs_int, preset.params.top_radiation_gain);
        let bot_basis = PlateModalBasis::build(
            &preset.bottom_bank,
            fs_int,
            preset.params.bottom_radiation_gain,
        );

        let nc = preset.params.num_rim_points;
        let mut phi_rim_t = Vec::with_capacity(nc);
        let mut phi_rim_b = Vec::with_capacity(nc);
        let mut rim_tilt_offset = Vec::with_capacity(nc);
        for j in 0..nc {
            let th = (j as f64) * (2.0 * PI / (nc as f64)) + 0.17;
            phi_rim_t.push(top_basis.spatial_si(
                &preset.top_bank,
                preset.params.rim_radius_norm,
                th,
            ));
            phi_rim_b.push(bot_basis.spatial_si(
                &preset.bottom_bank,
                preset.params.rim_radius_norm,
                th,
            ));
            rim_tilt_offset.push((preset.params.rim_tilt_mm * 1e-3) * 0.5 * (1.0 - th.cos()));
        }

        let sos_hf = butter_bandpass_sos(3, 4800.0, 16_800.0_f64.min(nyq_int * 0.90), fs_int)?;
        let sos_hf_scale = 1.0 / sos_hf.white_noise_rms_gain(4096);
        let sos_lo = butter_bandpass_sos(2, 170.0, 760.0_f64.min(nyq_int * 0.85), fs_int)?;
        let sos_lo_scale = 1.0 / sos_lo.white_noise_rms_gain(4096);
        let sos_air = butter_bandpass_sos(3, 6800.0, 17_500.0_f64.min(nyq_int * 0.90), fs_int)?;
        let sos_air_scale = 1.0 / sos_air.white_noise_rms_gain(4096);
        let sos_open = butter_bandpass_sos(3, 5500.0, 16_800.0_f64.min(nyq_int * 0.90), fs_int)?;
        let sos_open_scale = 1.0 / sos_open.white_noise_rms_gain(4096);

        let choke_step = cfg
            .choke_time_s
            .map(|t| (t * fs_int).round_ties_even() as u64);

        let mt = top_basis.len();
        let mb = bot_basis.len();
        let diag = HiHatDiagnostics {
            pedal_chick_character: cfg.pedal_chick_character,
            ..Default::default()
        };

        let is_f32 = cfg.backend == ComputeBackend::F32;
        let to_f32 = |v: &[f64]| -> Vec<f32> {
            if is_f32 {
                v.iter().map(|&x| x as f32).collect()
            } else {
                Vec::new()
            }
        };
        let a_t_re_f32 = to_f32(&top_basis.a_re);
        let a_t_im_f32 = to_f32(&top_basis.a_im);
        let b_t_re_f32 = to_f32(&top_basis.b_re);
        let b_t_im_f32 = to_f32(&top_basis.b_im);
        let g_t_re_f32 = to_f32(&top_basis.g_re);
        let g_t_im_f32 = to_f32(&top_basis.g_im);
        let inv_wd_t_f32 = to_f32(&top_basis.inv_wd);
        let s_over_wd_t_f32 = to_f32(&top_basis.s_over_wd);
        let a_b_re_f32 = to_f32(&bot_basis.a_re);
        let a_b_im_f32 = to_f32(&bot_basis.a_im);
        let b_b_re_f32 = to_f32(&bot_basis.b_re);
        let b_b_im_f32 = to_f32(&bot_basis.b_im);
        let g_b_re_f32 = to_f32(&bot_basis.g_re);
        let g_b_im_f32 = to_f32(&bot_basis.g_im);
        let inv_wd_b_f32 = to_f32(&bot_basis.inv_wd);
        let s_over_wd_b_f32 = to_f32(&bot_basis.s_over_wd);
        let phi_rim_t_f32 = if is_f32 {
            phi_rim_t
                .iter()
                .map(|r| r.iter().map(|&x| x as f32).collect())
                .collect()
        } else {
            Vec::new()
        };
        let phi_rim_b_f32 = if is_f32 {
            phi_rim_b
                .iter()
                .map(|r| r.iter().map(|&x| x as f32).collect())
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            top_bank: preset.top_bank.clone(),
            bot_bank: preset.bottom_bank.clone(),
            params: preset.params.clone(),
            rng_chick: Xoshiro256PlusPlus::from_seed_and_domain(cfg.chick_seed, DOMAIN_HIHAT_CHICK),
            rng_open: Xoshiro256PlusPlus::from_seed_and_domain(
                cfg.chick_seed.wrapping_add(77),
                DOMAIN_HIHAT_OPEN_SHIM,
            ),
            cfg,
            output_gain,
            fs_int,
            dt,
            top_basis,
            bot_basis,
            phi_rim_t,
            phi_rim_b,
            rim_tilt_offset,
            zt_re: vec![0.0; mt],
            zt_im: vec![0.0; mt],
            zb_re: vec![0.0; mb],
            zb_im: vec![0.0; mb],
            qt_buf: vec![0.0; mt],
            vt_buf: vec![0.0; mt],
            qb_buf: vec![0.0; mb],
            vb_buf: vec![0.0; mb],
            drive_t_buf: vec![0.0; mt],
            drive_b_buf: vec![0.0; mb],
            a_t_re_f32,
            a_t_im_f32,
            b_t_re_f32,
            b_t_im_f32,
            g_t_re_f32,
            g_t_im_f32,
            inv_wd_t_f32,
            s_over_wd_t_f32,
            a_b_re_f32,
            a_b_im_f32,
            b_b_re_f32,
            b_b_im_f32,
            g_b_re_f32,
            g_b_im_f32,
            inv_wd_b_f32,
            s_over_wd_b_f32,
            phi_rim_t_f32,
            phi_rim_b_f32,
            zt_re_f32: if is_f32 { vec![0.0; mt] } else { Vec::new() },
            zt_im_f32: if is_f32 { vec![0.0; mt] } else { Vec::new() },
            zb_re_f32: if is_f32 { vec![0.0; mb] } else { Vec::new() },
            zb_im_f32: if is_f32 { vec![0.0; mb] } else { Vec::new() },
            qt_buf_f32: if is_f32 { vec![0.0; mt] } else { Vec::new() },
            vt_buf_f32: if is_f32 { vec![0.0; mt] } else { Vec::new() },
            qb_buf_f32: if is_f32 { vec![0.0; mb] } else { Vec::new() },
            vb_buf_f32: if is_f32 { vec![0.0; mb] } else { Vec::new() },
            drive_t_f32: if is_f32 { vec![0.0; mt] } else { Vec::new() },
            drive_b_f32: if is_f32 { vec![0.0; mb] } else { Vec::new() },
            pedal_points: Vec::new(),
            prev_gap_m: 0.015,
            rim_in_contact: vec![false; nc],
            legacy_chick_triggered: false,
            cy55_chick_armed: true,
            active_chicks: Vec::new(),
            chick_event_counter: 0,
            sos_hf,
            sos_hf_scale,
            sos_lo,
            sos_lo_scale,
            sos_air,
            sos_air_scale,
            sos_open,
            sos_open_scale,
            queued_sticks: Vec::new(),
            event_counter: 0,
            active_stick: None,
            brush_state: None,
            choke_step,
            choke_decay_mult: (-38.0 * dt).exp(),
            int_clock: 0,
            decimator: StreamingDecimator::new(ov)?,
            diag,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate
    }

    pub fn backend(&self) -> ComputeBackend {
        self.cfg.backend
    }

    /// Causal processing latency [audio samples] (`12` when `oversample == 2`, `0` when `1`).
    pub fn latency_samples(&self) -> usize {
        if self.params.oversample > 1 {
            12
        } else {
            0
        }
    }

    /// Estimated natural open decay tail length [s].
    pub fn estimated_tail_s(&self) -> f64 {
        self.top_bank.max_t60_s().max(self.bot_bank.max_t60_s())
    }

    /// Runtime DSP state footprint (excluding Top/Bottom `ModeBank`s) [bytes].
    pub fn dsp_state_bytes(&self) -> usize {
        let mt = self.top_basis.len();
        let mb = self.bot_basis.len();
        let nc = self.phi_rim_t.len();
        let f64_elems = (mt + mb) * (8 + 5 + nc);
        let f32_elems = self.zt_re_f32.len() * 13
            + self.zb_re_f32.len() * 13
            + self.phi_rim_t_f32.len() * mt
            + self.phi_rim_b_f32.len() * mb;
        f64_elems * 8 + f32_elems * 4
    }

    /// Schedule a strike at `sample_offset` audio samples relative to current clock.
    pub fn schedule_strike_at_offset(
        &mut self,
        sample_offset: usize,
        event: &StrikeEvent,
    ) -> Result<()> {
        let ov = self.params.oversample as u64;
        let audio_clock = self.int_clock / ov;
        let mut ev = event.clone();
        ev.time_s = ((audio_clock + (sample_offset as u64)) as f64) / (self.cfg.sample_rate as f64);
        self.schedule_strike(&ev)
    }

    /// Trigger hand Choke at `sample_offset` audio samples relative to current clock.
    pub fn trigger_choke_at_offset(&mut self, sample_offset: usize) {
        let ov = self.params.oversample as u64;
        self.choke_step = Some(self.int_clock + (sample_offset as u64) * ov);
    }

    /// Render the next `out.len()` audio-rate samples into an `f32` buffer (zero heap allocs!).
    pub fn render_block_f32(&mut self, out: &mut [f32]) {
        let mut tmp = [0.0_f64; 64];
        let mut pos = 0;
        while pos < out.len() {
            let chunk = (out.len() - pos).min(64);
            self.render_block(&mut tmp[..chunk]);
            for i in 0..chunk {
                out[pos + i] = tmp[i] as f32;
            }
            pos += chunk;
        }
    }

    pub fn top_mode_count(&self) -> usize {
        self.top_basis.len()
    }

    pub fn bottom_mode_count(&self) -> usize {
        self.bot_basis.len()
    }

    pub fn diagnostics(&self) -> &HiHatDiagnostics {
        &self.diag
    }

    pub fn top_bank(&self) -> &ModeBank {
        &self.top_bank
    }

    pub fn bottom_bank(&self) -> &ModeBank {
        &self.bot_bank
    }

    pub fn params(&self) -> &HiHatPairParams {
        &self.params
    }

    /// Set the piecewise-linear pedal opening trajectory without resetting modal vibration state!
    pub fn set_pedal_trajectory(&mut self, points: &[PedalControlPoint]) -> Result<()> {
        let mut sorted = Vec::with_capacity(points.len());
        for pt in points {
            sorted.push(PedalControlPoint::new(pt.time_s, pt.gap_mm)?);
        }
        sorted.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        self.pedal_points = sorted;
        if self.int_clock == 0 {
            self.prev_gap_m = self.eval_gap_m(0.0);
        }
        Ok(())
    }

    /// Append a pedal control point at runtime without clearing modal states.
    pub fn push_pedal_point(&mut self, pt: PedalControlPoint) -> Result<()> {
        let validated = PedalControlPoint::new(pt.time_s, pt.gap_mm)?;
        self.pedal_points.push(validated);
        self.pedal_points
            .sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        Ok(())
    }

    /// Schedule a stick strike on the Top Hi-Hat cymbal.
    pub fn schedule_strike(&mut self, event: &StrikeEvent) -> Result<()> {
        event.validate()?;
        if event.velocity <= 0.0 {
            return Ok(());
        }
        let start_step = (event.time_s * self.fs_int).round_ties_even() as u64;
        let idx = self.event_counter;
        self.event_counter += 1;
        self.queued_sticks.push(QueuedHiHatStick {
            start_step,
            event_index: idx,
            event: event.clone(),
        });
        self.queued_sticks
            .sort_by_key(|q| (q.start_step, q.event_index));
        Ok(())
    }

    pub fn schedule_strikes(&mut self, events: &[StrikeEvent]) -> Result<()> {
        for ev in events {
            self.schedule_strike(ev)?;
        }
        Ok(())
    }

    /// Schedule hand Choke onset time [s] without resetting modal states.
    pub fn set_choke_time(&mut self, choke_time_s: Option<f64>) -> Result<()> {
        if let Some(t) = choke_time_s {
            if !t.is_finite() || t < 0.0 {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "choke_time_s must be finite and >= 0, got {t}"
                )));
            }
            self.choke_step = Some((t * self.fs_int).round_ties_even() as u64);
        } else {
            self.choke_step = None;
        }
        Ok(())
    }

    /// Reset all modal states, contact states, pedal/chick states, filters, and PRNGs to rest.
    pub fn reset(&mut self) {
        self.zt_re.fill(0.0);
        self.zt_im.fill(0.0);
        self.zb_re.fill(0.0);
        self.zb_im.fill(0.0);
        self.zt_re_f32.fill(0.0);
        self.zt_im_f32.fill(0.0);
        self.zb_re_f32.fill(0.0);
        self.zb_im_f32.fill(0.0);
        self.rim_in_contact.fill(false);
        self.legacy_chick_triggered = false;
        self.cy55_chick_armed = true;
        self.active_chicks.clear();
        self.chick_event_counter = 0;
        self.rng_chick =
            Xoshiro256PlusPlus::from_seed_and_domain(self.cfg.chick_seed, DOMAIN_HIHAT_CHICK);
        self.rng_open = Xoshiro256PlusPlus::from_seed_and_domain(
            self.cfg.chick_seed.wrapping_add(77),
            DOMAIN_HIHAT_OPEN_SHIM,
        );
        self.sos_hf.reset();
        self.sos_lo.reset();
        self.sos_air.reset();
        self.sos_open.reset();
        self.queued_sticks.clear();
        self.event_counter = 0;
        self.active_stick = None;
        if let Some(bs) = &mut self.brush_state {
            bs.zt_re.fill(0.0);
            bs.zt_im.fill(0.0);
            bs.zb_re.fill(0.0);
            bs.zb_im.fill(0.0);
            bs.runtime.reset();
            bs.sos_sz.reset();
            bs.rng_sz = Xoshiro256PlusPlus::from_seed_and_domain(
                bs.params.seed.wrapping_add(707),
                DOMAIN_HIHAT_OPEN_SHIM,
            );
            bs.sample_clock = 0;
        }
        self.int_clock = 0;
        self.prev_gap_m = self.eval_gap_m(0.0);
        self.decimator.reset();
        self.diag = HiHatDiagnostics {
            pedal_chick_character: self.cfg.pedal_chick_character,
            ..HiHatDiagnostics::default()
        };
    }

    /// Evaluate piecewise-linear pedal gap `g(t)` [m] at time `t_s`.
    pub fn eval_gap_m(&self, t_s: f64) -> f64 {
        if self.pedal_points.is_empty() {
            return 0.015;
        }
        let first = &self.pedal_points[0];
        if t_s <= first.time_s {
            return first.gap_mm * 1e-3;
        }
        let last = &self.pedal_points[self.pedal_points.len() - 1];
        if t_s >= last.time_s {
            return last.gap_mm * 1e-3;
        }
        let hi = self.pedal_points.partition_point(|p| p.time_s <= t_s);
        let lo = hi.saturating_sub(1);
        let p0 = &self.pedal_points[lo];
        let p1 = &self.pedal_points[hi];
        let dt_seg = p1.time_s - p0.time_s;
        if dt_seg <= 1e-12 {
            return p1.gap_mm * 1e-3;
        }
        let u = (t_s - p0.time_s) / dt_seg;
        ((1.0 - u) * p0.gap_mm + u * p1.gap_mm) * 1e-3
    }

    /// Configure Brush-on-Hi-Hat playback on this `HiHatEngine` instance (reuses Top/Bottom
    /// modal banks, gap-dependent damping, half-open rim sizzle, and pedal trajectory!).
    pub fn set_brush_gestures(
        &mut self,
        params: BrushParams,
        gestures: &[BrushGesture],
    ) -> Result<()> {
        params.validate()?;
        for g in gestures {
            g.validate()?;
        }
        let sr = self.cfg.sample_rate;
        let sr_f = sr as f64;
        let dt = 1.0 / sr_f;
        let nyq = 0.5 * sr_f;

        let build_audio_poles = |bank: &ModeBank, idxs: &[usize]| {
            let m = idxs.len();
            let mut a_re = Vec::with_capacity(m);
            let mut a_im = Vec::with_capacity(m);
            let mut b_re = Vec::with_capacity(m);
            let mut b_im = Vec::with_capacity(m);
            let mut g_re = Vec::with_capacity(m);
            let mut g_im = Vec::with_capacity(m);
            for &k in idxs {
                let w0 = 2.0 * PI * bank.frequencies_hz[k];
                let s = bank.decay_rates[k];
                let wd = (w0 * w0 - s * s).max(1e-6).sqrt();
                let p_re = -s;
                let p_im = -wd;
                let denom = p_re * p_re + p_im * p_im;
                let r_e = (-s * dt).exp();
                let ang = wd * dt;
                let ar = r_e * ang.cos();
                let ai = -r_e * ang.sin();
                let br = ((ar - 1.0) * p_re + ai * p_im) / denom;
                let bi = (ai * p_re - (ar - 1.0) * p_im) / denom;
                let rw = bank.radiation_weights[k];
                a_re.push(ar);
                a_im.push(ai);
                b_re.push(br);
                b_im.push(bi);
                g_re.push(rw);
                g_im.push(-rw * (s / wd));
            }
            (a_re, a_im, b_re, b_im, g_re, g_im)
        };

        let (a_t_re, a_t_im, b_t_re, b_t_im, g_t_re, g_t_im) =
            build_audio_poles(&self.top_bank, &self.top_basis.active_indices);
        let (a_b_re, a_b_im, b_b_re, b_b_im, g_b_re, g_b_im) =
            build_audio_poles(&self.bot_bank, &self.bot_basis.active_indices);

        let raw_impacts = build_brush_micro_impacts(gestures, &params, sr);
        let mut impacts = Vec::with_capacity(raw_impacts.len());
        for imp in raw_impacts {
            let sp_t = self
                .top_bank
                .spatial_response(imp.radius_norm, imp.angle_rad);
            let sp_b = self
                .bot_bank
                .spatial_response((imp.radius_norm + 0.05).min(0.95), imp.angle_rad);
            let mut drv_top = Vec::with_capacity(self.top_basis.len());
            for &k in &self.top_basis.active_indices {
                drv_top.push(sp_t[k] * self.top_bank.excitation_gains[k]);
            }
            let mut drv_bot = Vec::with_capacity(self.bot_basis.len());
            for &k in &self.bot_basis.active_indices {
                drv_bot.push(sp_b[k] * self.bot_bank.excitation_gains[k]);
            }
            impacts.push(QueuedHiHatBrushImpact {
                start_sample: imp.start_sample,
                pulse: imp.pulse,
                drv_top,
                drv_bot,
            });
        }

        let runtime = BrushStreamingRuntime::new(params.clone(), sr, self.top_basis.len(), true)?;
        let sos_sz = butter_bandpass_sos(3, 5500.0, 17_000.0_f64.min(nyq * 0.92), sr_f)?;
        let sos_sz_scale = 1.0 / sos_sz.white_noise_rms_gain(4096);

        self.brush_state = Some(Box::new(HiHatBrushState {
            rng_sz: Xoshiro256PlusPlus::from_seed_and_domain(
                params.seed.wrapping_add(707),
                DOMAIN_HIHAT_OPEN_SHIM,
            ),
            params,
            gestures: gestures.to_vec(),
            impacts,
            runtime,
            a_t_re,
            a_t_im,
            b_t_re,
            b_t_im,
            g_t_re,
            g_t_im,
            a_b_re,
            a_b_im,
            b_b_re,
            b_b_im,
            g_b_re,
            g_b_im,
            zt_re: vec![0.0; self.top_basis.len()],
            zt_im: vec![0.0; self.top_basis.len()],
            zb_re: vec![0.0; self.bot_basis.len()],
            zb_im: vec![0.0; self.bot_basis.len()],
            sos_sz,
            sos_sz_scale,
            sample_clock: 0,
        }));
        Ok(())
    }

    /// Render the next `out.len()` audio-rate samples into `out` (strictly block-size invariant!).
    pub fn render_block(&mut self, out: &mut [f64]) {
        let ov = self.params.oversample;
        let mut ov_buf = [0.0_f64; 4];
        match self.cfg.backend {
            ComputeBackend::F64Reference => {
                for slot in out.iter_mut() {
                    for sub in ov_buf.iter_mut().take(ov) {
                        *sub = self.step_internal_sample();
                    }
                    let mut y = self.decimator.decimate_step(&ov_buf[..ov]) * self.output_gain;
                    if self.brush_state.is_some() {
                        y += self.step_brush_audio_sample() * self.output_gain;
                    }
                    *slot = y;
                }
            }
            ComputeBackend::F64Optimized => {
                for slot in out.iter_mut() {
                    for sub in ov_buf.iter_mut().take(ov) {
                        *sub = self.step_internal_sample_f64_opt();
                    }
                    let mut y = self.decimator.decimate_step(&ov_buf[..ov]) * self.output_gain;
                    if self.brush_state.is_some() {
                        y += self.step_brush_audio_sample() * self.output_gain;
                    }
                    *slot = y;
                }
            }
            ComputeBackend::F32 => {
                for slot in out.iter_mut() {
                    for sub in ov_buf.iter_mut().take(ov) {
                        *sub = self.step_internal_sample_f32();
                    }
                    let mut y = self.decimator.decimate_step(&ov_buf[..ov]) * self.output_gain;
                    if self.brush_state.is_some() {
                        y += self.step_brush_audio_sample() * self.output_gain;
                    }
                    *slot = y;
                    // Subnormal flush anchored to the absolute internal clock (block-size invariant).
                    if self.int_clock % 1024 < (ov as u64) {
                        flush_subnormals_f32(&mut self.zt_re_f32);
                        flush_subnormals_f32(&mut self.zt_im_f32);
                        flush_subnormals_f32(&mut self.zb_re_f32);
                        flush_subnormals_f32(&mut self.zb_im_f32);
                    }
                }
            }
        }
    }

    fn step_brush_audio_sample(&mut self) -> f64 {
        let sr = self.cfg.sample_rate as f64;
        let dt = 1.0 / sr;
        let ov = self.params.oversample as u64;
        let choke_audio = self.choke_step.map(|cs| cs / ov);

        // Compute pedal gap at current brush audio sample
        let n_bs = match &self.brush_state {
            Some(bs) => bs.sample_clock,
            None => return 0.0,
        };
        let t_now = (n_bs as f64) * dt;
        let g_mid = self.eval_gap_m(t_now);
        let choked = choke_audio.is_some_and(|c| n_bs >= c);

        let g_air_scale = 0.0020_f64;
        let g_closed_scale = 0.0005_f64;
        let mut extra_damp = 0.0_f64;
        if g_mid < g_air_scale {
            let w_air = (1.0 - g_mid.max(0.0) / g_air_scale).max(0.0);
            extra_damp += self.params.air_cavity_damping_1_s * w_air * w_air;
        }
        if g_mid < g_closed_scale {
            let clamp_f = 1.0 / (1.0 + ((g_mid - 0.00005) / (0.25 * g_closed_scale)).exp());
            extra_damp += self.params.closed_extra_damping_1_s * clamp_f;
        }
        let mut damp_mult = if extra_damp > 0.0 {
            (-extra_damp * dt).exp()
        } else {
            1.0
        };
        if choked {
            damp_mult *= (-42.0 * dt).exp();
        }
        let bot_couple = if g_mid < 0.0012 {
            0.42
        } else if g_mid < 0.003 {
            0.18
        } else {
            0.02
        };

        let Some(bs) = &mut self.brush_state else {
            return 0.0;
        };
        let mt = bs.zt_re.len();
        let mb = bs.zb_re.len();

        // Advance Top & Bottom modal poles
        for k in 0..mt {
            let zr = bs.zt_re[k];
            let zi = bs.zt_im[k];
            let ar = bs.a_t_re[k] * damp_mult;
            let ai = bs.a_t_im[k] * damp_mult;
            bs.zt_re[k] = ar * zr - ai * zi;
            bs.zt_im[k] = ar * zi + ai * zr;
        }
        for k in 0..mb {
            let zr = bs.zb_re[k];
            let zi = bs.zb_im[k];
            let ar = bs.a_b_re[k] * damp_mult;
            let ai = bs.a_b_im[k] * damp_mult;
            bs.zb_re[k] = ar * zr - ai * zi;
            bs.zb_im[k] = ar * zi + ai * zr;
        }

        // Micro-bristle impacts overlapping sample n_bs
        for imp in &bs.impacts {
            if n_bs >= imp.start_sample {
                let off = (n_bs - imp.start_sample) as usize;
                if off < imp.pulse.len() {
                    let f_n = imp.pulse[off];
                    if f_n != 0.0 {
                        for k in 0..mt {
                            let fk = f_n * imp.drv_top[k];
                            bs.zt_re[k] += bs.b_t_re[k] * fk;
                            bs.zt_im[k] += bs.b_t_im[k] * fk;
                        }
                        if bot_couple > 0.01 {
                            let fb_scale = bot_couple * f_n;
                            for k in 0..mb {
                                let fk = fb_scale * imp.drv_bot[k];
                                bs.zb_re[k] += bs.b_b_re[k] * fk;
                                bs.zb_im[k] += bs.b_b_im[k] * fk;
                            }
                        }
                    }
                }
            }
        }

        // Continuous brush fan friction + direct wire scrape
        let dir_scrape = bs.runtime.step_sample(
            n_bs,
            choked,
            &bs.gestures,
            &self.top_bank,
            &self.top_basis.active_indices,
            &bs.b_t_re,
            &bs.b_t_im,
            &mut bs.zt_re,
            &mut bs.zt_im,
        );

        let mut y = dir_scrape;
        for k in 0..mt {
            y += bs.g_t_re[k] * bs.zt_re[k] - bs.g_t_im[k] * bs.zt_im[k];
        }
        for k in 0..mb {
            y += bs.g_b_re[k] * bs.zb_re[k] - bs.g_b_im[k] * bs.zb_im[k];
        }

        // Half-open rim sizzle
        let sz_raw = bs.sos_sz.process(bs.rng_sz.next_normal_f64()) * bs.sos_sz_scale;
        if (0.00005..=0.0022).contains(&g_mid) && !choked {
            let sizzle_w = (-0.5 * ((g_mid - 0.00055) / 0.00055).powi(2)).exp();
            if sizzle_w > 0.02 {
                let mut zt_sq = 0.0_f64;
                for k in 0..mt {
                    zt_sq += bs.zt_re[k] * bs.zt_re[k] + bs.zt_im[k] * bs.zt_im[k];
                }
                let zt_rms = zt_sq.sqrt();
                if zt_rms > 1e-6 {
                    y += 0.012 * sizzle_w * (zt_rms / 0.04).min(1.0) * sz_raw;
                }
            }
        }

        bs.sample_clock = n_bs + 1;
        y
    }

    /// Convenience offline render of stick events + pedal trajectory.
    pub fn render_offline(
        &mut self,
        stick_events: &[StrikeEvent],
        pedal_points: &[PedalControlPoint],
        duration_s: f64,
    ) -> Result<Vec<f64>> {
        if !duration_s.is_finite() || duration_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "duration_s must be finite and >= 0, got {duration_s}"
            )));
        }
        self.reset();
        self.set_pedal_trajectory(pedal_points)?;
        self.schedule_strikes(stick_events)?;
        let n_samples = (duration_s * (self.cfg.sample_rate as f64)).round_ties_even() as usize;
        let mut buf = vec![0.0_f64; n_samples];
        self.render_block(&mut buf);
        Ok(buf)
    }

    /// Single oversampled (96 kHz) dual-shell physics step.
    fn step_internal_sample(&mut self) -> f64 {
        let n = self.int_clock;
        let dt = self.dt;
        let mt = self.top_basis.len();
        let mb = self.bot_basis.len();
        let nc = self.params.num_rim_points;
        let choked = self.choke_step.is_some_and(|c| n >= c);
        let use_cy55_chick = self.cfg.pedal_chick_character > 1e-6;
        let use_open_shim = self.cfg.open_shimmer > 1e-6;

        // 0. Evaluate pedal gap g(t) and closing speed dg/dt
        let t_now = (n as f64) * dt;
        let g_n = self.eval_gap_m(t_now);
        let dg_n = if n == 0 {
            let g_next = self.eval_gap_m(dt);
            (g_next - g_n) / dt
        } else {
            (g_n - self.prev_gap_m) / dt
        };
        self.prev_gap_m = g_n;

        // 1. Activate any stick strikes scheduled at internal step `n`
        while let Some(front) = self.queued_sticks.first() {
            if front.start_step > n {
                break;
            }
            let q = self.queued_sticks.remove(0);
            if q.start_step != n {
                continue;
            }
            let phi_stick =
                self.top_basis
                    .spatial_si(&self.top_bank, q.event.radius_norm, q.event.angle_rad);
            let mut w_imp = 0.0_f64;
            let mut wdot_imp = 0.0_f64;
            for (k, &phi_k) in phi_stick.iter().enumerate().take(mt) {
                let qk = -self.zt_im[k] * self.top_basis.inv_wd[k];
                let vk = self.zt_re[k] + self.top_basis.s_over_wd[k] * self.zt_im[k];
                w_imp += phi_k * qk;
                wdot_imp += phi_k * vk;
            }
            let sp = &self.params.hertz_stick;
            let v0 = sp.max_impact_velocity_m_s * q.event.velocity.powf(sp.velocity_exponent);
            let v_rel0 = (v0 + wdot_imp).max(0.2 * v0);
            let k_h =
                stick_stiffness_for_hardness(q.event.stick_hardness, sp.contact_stiffness_base);
            let mu_h =
                0.75 * (1.0 - sp.restitution_coeff * sp.restitution_coeff) / v_rel0.max(0.05);
            let steps_left = (sp.max_contact_window_ms * 1e-3 * self.fs_int)
                .round_ties_even()
                .max(1.0) as usize;
            self.active_stick = Some(HiHatStickState {
                x_s: w_imp,
                v_s: -v0,
                k_h,
                mu_h,
                phi_stick,
                touched: false,
                steps_left,
            });
        }

        // 2. Improved CY5.5 Pedal Chick onset detection (streaming, zero lookahead!)
        if use_cy55_chick {
            if g_n > 0.0028 {
                self.cy55_chick_armed = true;
            }
            if self.cy55_chick_armed && dg_n < -0.14 && g_n <= 0.0018 {
                self.cy55_chick_armed = false;
                self.diag.chick_events_detected += 1;
                let ev_idx = self.chick_event_counter;
                self.chick_event_counter += 1;

                let v_close = (-dg_n).clamp(0.25, 2.2);
                let vel_scale = (v_close / 0.85).powf(0.85);
                let mut rim_hit_times_s = Vec::with_capacity(nc);
                for j in 0..nc {
                    let u_j = 0.5
                        * (event_uniform_signed(self.cfg.chick_seed, ev_idx * 32 + (j as u64), 1)
                            + 1.0);
                    let t_hit = ((j as f64) / ((nc.saturating_sub(1)).max(1) as f64)) * 0.0165
                        + u_j * 0.0018;
                    rim_hit_times_s.push(t_hit);
                }
                self.active_chicks.push(ActivePedalChick {
                    elapsed_steps: 0,
                    exciter_len_steps: (0.140 * self.fs_int).round_ties_even() as usize,
                    relax_len_steps: (0.240 * self.fs_int).round_ties_even() as usize,
                    vel_scale,
                    char_amt: self.cfg.pedal_chick_character.clamp(0.0, 1.2),
                    rim_hit_times_s,
                });
            }
        }

        let need_rim = (g_n < 0.0035) || (dg_n < -0.05) || !self.active_chicks.is_empty();

        // 3. Unilateral stick-on-Top Hertz contact (+w upward, stick moves downward)
        let mut f_stick = 0.0_f64;
        let mut stick_phi_opt: Option<Vec<f64>> = None;
        if let Some(st) = &mut self.active_stick {
            let mut w_st = 0.0_f64;
            let mut wdot_st = 0.0_f64;
            for k in 0..mt {
                let qk = -self.zt_im[k] * self.top_basis.inv_wd[k];
                let vk = self.zt_re[k] + self.top_basis.s_over_wd[k] * self.zt_im[k];
                w_st += st.phi_stick[k] * qk;
                wdot_st += st.phi_stick[k] * vk;
            }
            let alpha_s = w_st - st.x_s;
            let alpha_s_dot = wdot_st - st.v_s;
            if alpha_s > 0.0 {
                let f_raw = st.k_h * alpha_s.powf(1.5) * (1.0 + st.mu_h * alpha_s_dot);
                f_stick = f_raw.max(0.0);
            }
            if f_stick > 0.0 {
                st.touched = true;
                if f_stick > self.diag.peak_stick_force_n {
                    self.diag.peak_stick_force_n = f_stick;
                }
                self.diag.total_stick_impulse_ns += f_stick * dt;
                stick_phi_opt = Some(st.phi_stick.clone());
            }
            if f_stick < self.diag.min_stick_force_n {
                self.diag.min_stick_force_n = f_stick;
            }
            st.v_s += (f_stick / self.params.hertz_stick.stick_mass_kg) * dt;
            st.x_s += st.v_s * dt;
            st.steps_left = st.steps_left.saturating_sub(1);
            let separated = (st.touched
                && (st.x_s - w_st) > self.params.hertz_stick.clearance_m
                && st.v_s > wdot_st)
                || st.steps_left == 0;
            if separated {
                self.active_stick = None;
            }
        }

        // 4. Multi-point unilateral inter-cymbal rim contact + CY5.5 progressive chick excitation
        let mut f_rim_tot = vec![0.0_f64; nc];
        let mut any_rim_force = false;

        if need_rim {
            let g_eff = g_n.max(0.0);
            // Legacy CY5 single-spike chick trigger when pedal_chick_character == 0.0
            let mut trigger_legacy_chick = false;
            if !use_cy55_chick {
                if dg_n < -0.15 && g_n <= 0.0004 && !self.legacy_chick_triggered {
                    trigger_legacy_chick = true;
                    self.legacy_chick_triggered = true;
                    self.diag.chick_events_detected += 1;
                } else if g_n > 0.002 {
                    self.legacy_chick_triggered = false;
                }
            }

            for (j, f_rim_slot) in f_rim_tot.iter_mut().enumerate().take(nc) {
                let mut wt = 0.0_f64;
                let mut wdt = 0.0_f64;
                for k in 0..mt {
                    let qk = -self.zt_im[k] * self.top_basis.inv_wd[k];
                    let vk = self.zt_re[k] + self.top_basis.s_over_wd[k] * self.zt_im[k];
                    wt += self.phi_rim_t[j][k] * qk;
                    wdt += self.phi_rim_t[j][k] * vk;
                }
                let mut wb = 0.0_f64;
                let mut wdb = 0.0_f64;
                for k in 0..mb {
                    let qk = -self.zb_im[k] * self.bot_basis.inv_wd[k];
                    let vk = self.zb_re[k] + self.bot_basis.s_over_wd[k] * self.zb_im[k];
                    wb += self.phi_rim_b[j][k] * qk;
                    wdb += self.phi_rim_b[j][k] * vk;
                }

                let mut delta = wb - (wt + g_eff + self.rim_tilt_offset[j]);
                let delta_dot = wdb - (wdt + dg_n);
                if trigger_legacy_chick {
                    let chick_speed = dg_n.abs().min(2.5);
                    let chick_delta =
                        (0.00018 * chick_speed - self.rim_tilt_offset[j] * 0.4).max(0.0);
                    if chick_delta > delta {
                        delta = chick_delta;
                    }
                }

                if delta > 0.0 {
                    let f_raw = (self.params.rim_stiffness_k_hh
                        * delta.powf(1.5)
                        * (1.0 + self.params.rim_damping_coeff * delta_dot).max(0.0))
                    .min(450.0);
                    *f_rim_slot = f_raw;
                    any_rim_force = true;
                    if f_raw > 0.05 && !self.rim_in_contact[j] {
                        self.diag.total_rim_impacts += 1;
                    }
                    self.rim_in_contact[j] = f_raw > 0.05;
                    if f_raw > self.diag.peak_rim_force_n {
                        self.diag.peak_rim_force_n = f_raw;
                    }
                    if f_raw < self.diag.min_rim_force_n {
                        self.diag.min_rim_force_n = f_raw;
                    }
                    self.diag.total_rim_impulse_ns += f_raw * dt;
                } else {
                    self.rim_in_contact[j] = false;
                }
            }
        }

        // Advance streaming CY5.5 progressive Pedal Chick voices
        let mut chick_direct_sample = 0.0_f64;
        let mut relax_factor = 1.0_f64;
        if use_cy55_chick && !self.active_chicks.is_empty() {
            let hf_scrape =
                self.sos_hf.process(self.rng_chick.next_normal_f64()) * self.sos_hf_scale;
            let lo_puff = self.sos_lo.process(self.rng_chick.next_normal_f64()) * self.sos_lo_scale;
            let air_chk =
                self.sos_air.process(self.rng_chick.next_normal_f64()) * self.sos_air_scale;

            for ch in &mut self.active_chicks {
                let t_loc = (ch.elapsed_steps as f64) * dt;
                if ch.elapsed_steps < ch.exciter_len_steps {
                    let t_peak = 0.0175_f64;
                    let rise_env = if t_loc < t_peak {
                        (t_loc / t_peak).powf(1.8)
                    } else {
                        (-(t_loc - t_peak) / 0.022).exp()
                    };
                    let hf_pos = hf_scrape.max(0.0);
                    for (j, &t_hit) in ch.rim_hit_times_s.iter().enumerate() {
                        let dt_j = t_loc - t_hit;
                        let pulse_j = if (0.0..=0.0014).contains(&dt_j) {
                            (PI * dt_j / 0.0014).sin().powi(2)
                        } else {
                            0.0
                        };
                        let f_j =
                            ch.char_amt * ch.vel_scale * (14.0 * pulse_j + 6.5 * rise_env * hf_pos);
                        if f_j > 0.0 {
                            f_rim_tot[j] += f_j;
                            any_rim_force = true;
                            if f_j > self.diag.peak_rim_force_n {
                                self.diag.peak_rim_force_n = f_j;
                            }
                            self.diag.total_rim_impulse_ns += f_j * dt;
                        }
                    }

                    let lo_env = (-0.5 * ((t_loc - 0.018) / 0.0065).powi(2)).exp()
                        * (1.0 - (-t_loc / 0.004).exp());
                    let air_env = if t_loc < 0.0185 {
                        (t_loc / 0.0185).powf(2.1)
                    } else {
                        (-(t_loc - 0.0185) / 0.028).exp()
                    };
                    chick_direct_sample += ch.char_amt
                        * ch.vel_scale
                        * (0.0210 * lo_env * lo_puff + 0.0195 * air_env * air_chk);
                }

                if ch.elapsed_steps < ch.relax_len_steps {
                    let rf = 1.0 - 0.45 * (-t_loc / 0.085).exp();
                    if rf < relax_factor {
                        relax_factor = rf;
                    }
                }
                ch.elapsed_steps += 1;
            }
            self.active_chicks
                .retain(|c| c.elapsed_steps < c.relax_len_steps.max(c.exciter_len_steps));
        }

        // 5. Gap-dependent clamping friction + approximate air-cavity damping multiplier
        let g_air_scale = self.params.air_cavity_gap_mm * 1e-3;
        let g_closed_scale = self.params.closed_gap_scale_mm * 1e-3;
        let mut extra_damp = 0.0_f64;
        if g_n < g_air_scale {
            let w_air = (1.0 - g_n.max(0.0) / g_air_scale).max(0.0);
            extra_damp += self.params.air_cavity_damping_1_s * w_air * w_air;
        }
        if g_n < g_closed_scale {
            let clamp_frac = 1.0 / (1.0 + ((g_n - 0.00005) / (0.25 * g_closed_scale)).exp());
            extra_damp += self.params.closed_extra_damping_1_s * clamp_frac * relax_factor;
        }
        let mut damp_mult = if extra_damp > 0.0 {
            (-extra_damp * dt).exp()
        } else {
            1.0
        };
        if choked {
            damp_mult *= self.choke_decay_mult;
        }

        // 6. Optional CY5.5 Open-Hi-Hat Givens diffusion (only when wide open g > 5 mm & not choked)
        if use_open_shim && g_n > 0.005 && !choked && n.is_multiple_of(96) {
            let mut zt_sq = 0.0_f64;
            for k in 0..mt {
                zt_sq += self.zt_re[k] * self.zt_re[k] + self.zt_im[k] * self.zt_im[k];
            }
            let zt_rms = zt_sq.sqrt();
            if zt_rms > 1e-6 {
                let off = ((n / 96) & 1) as usize;
                let npairs = mt.saturating_sub(off) / 2;
                let ang_scale = 0.035 * self.cfg.open_shimmer * (zt_rms / 0.05).min(1.0);
                for p in 0..npairs {
                    let ia = off + 2 * p;
                    let ib = ia + 1;
                    let th = ang_scale * self.rng_open.next_normal_f64();
                    let c = th.cos();
                    let s = th.sin();
                    let zar = self.zt_re[ia];
                    let zai = self.zt_im[ia];
                    let zbr = self.zt_re[ib];
                    let zbi = self.zt_im[ib];
                    self.zt_re[ia] = c * zar - s * zbr;
                    self.zt_im[ia] = c * zai - s * zbi;
                    self.zt_re[ib] = s * zar + c * zbr;
                    self.zt_im[ib] = s * zai + c * zbi;
                }
            }
        }

        // 7. Update Top & Bottom modal states (exact ZOH + gap/choke damping)
        for k in 0..mt {
            let zr = self.zt_re[k];
            let zi = self.zt_im[k];
            let ar = self.top_basis.a_re[k] * damp_mult;
            let ai = self.top_basis.a_im[k] * damp_mult;
            let mut nzr = ar * zr - ai * zi;
            let mut nzi = ar * zi + ai * zr;
            let mut drive_t = 0.0_f64;
            if let Some(phi) = &stick_phi_opt {
                drive_t -= phi[k] * f_stick;
            }
            if any_rim_force {
                for (j, &fr) in f_rim_tot.iter().enumerate() {
                    if fr != 0.0 {
                        drive_t += fr * self.phi_rim_t[j][k];
                    }
                }
            }
            if drive_t != 0.0 {
                nzr += self.top_basis.b_re[k] * drive_t;
                nzi += self.top_basis.b_im[k] * drive_t;
            }
            self.zt_re[k] = nzr;
            self.zt_im[k] = nzi;
        }

        for k in 0..mb {
            let zr = self.zb_re[k];
            let zi = self.zb_im[k];
            let ar = self.bot_basis.a_re[k] * damp_mult;
            let ai = self.bot_basis.a_im[k] * damp_mult;
            let mut nzr = ar * zr - ai * zi;
            let mut nzi = ar * zi + ai * zr;
            if any_rim_force {
                let mut drive_b = 0.0_f64;
                for (j, &fr) in f_rim_tot.iter().enumerate() {
                    if fr != 0.0 {
                        drive_b -= fr * self.phi_rim_b[j][k];
                    }
                }
                if drive_b != 0.0 {
                    nzr += self.bot_basis.b_re[k] * drive_b;
                    nzi += self.bot_basis.b_im[k] * drive_b;
                }
            }
            self.zb_re[k] = nzr;
            self.zb_im[k] = nzi;
        }

        // 8. Acoustic readout (Top + Bottom + gated CY5.5 direct Chick / Open Shimmer)
        let mut y_t = 0.0_f64;
        for k in 0..mt {
            y_t += self.top_basis.g_re[k] * self.zt_re[k] - self.top_basis.g_im[k] * self.zt_im[k];
        }
        let mut y_b = 0.0_f64;
        for k in 0..mb {
            y_b += self.bot_basis.g_re[k] * self.zb_re[k] - self.bot_basis.g_im[k] * self.zb_im[k];
        }
        let mut y_tot = y_t + y_b;

        if use_cy55_chick && !choked {
            y_tot += chick_direct_sample;
        }

        if use_open_shim {
            let os_raw =
                self.sos_open.process(self.rng_open.next_normal_f64()) * self.sos_open_scale;
            if g_n > 0.005 && !choked {
                let mut hi_sq = 0.0_f64;
                for k in 0..mt {
                    if self.top_basis.hi_mask[k] {
                        hi_sq += self.zt_re[k] * self.zt_re[k] + self.zt_im[k] * self.zt_im[k];
                    }
                }
                let hi_rms = hi_sq.sqrt();
                if hi_rms > 1e-6 {
                    y_tot += 0.0030 * self.cfg.open_shimmer * (hi_rms / 0.03).min(1.2) * os_raw;
                }
            }
        }

        self.int_clock = n + 1;
        y_tot
    }

    /// Shared zero-allocation helper advancing streaming CY5.5 Pedal Chick voices.
    fn advance_active_chicks(
        &mut self,
        f_rim_tot: &mut [f64; 16],
        any_rim_force: &mut bool,
    ) -> (f64, f64) {
        let dt = self.dt;
        let mut chick_direct_sample = 0.0_f64;
        let mut relax_factor = 1.0_f64;
        if self.cfg.pedal_chick_character <= 1e-6 || self.active_chicks.is_empty() {
            return (0.0, 1.0);
        }
        let hf_scrape = self.sos_hf.process(self.rng_chick.next_normal_f64()) * self.sos_hf_scale;
        let lo_puff = self.sos_lo.process(self.rng_chick.next_normal_f64()) * self.sos_lo_scale;
        let air_chk = self.sos_air.process(self.rng_chick.next_normal_f64()) * self.sos_air_scale;

        for ch in &mut self.active_chicks {
            let t_loc = (ch.elapsed_steps as f64) * dt;
            if ch.elapsed_steps < ch.exciter_len_steps {
                let t_peak = 0.0175_f64;
                let rise_env = if t_loc < t_peak {
                    (t_loc / t_peak).powf(1.8)
                } else {
                    (-(t_loc - t_peak) / 0.022).exp()
                };
                let hf_pos = hf_scrape.max(0.0);
                for (j, &t_hit) in ch.rim_hit_times_s.iter().enumerate() {
                    let dt_j = t_loc - t_hit;
                    let pulse_j = if (0.0..=0.0014).contains(&dt_j) {
                        (PI * dt_j / 0.0014).sin().powi(2)
                    } else {
                        0.0
                    };
                    let f_j =
                        ch.char_amt * ch.vel_scale * (14.0 * pulse_j + 6.5 * rise_env * hf_pos);
                    if f_j > 0.0 {
                        f_rim_tot[j] += f_j;
                        *any_rim_force = true;
                        if f_j > self.diag.peak_rim_force_n {
                            self.diag.peak_rim_force_n = f_j;
                        }
                        self.diag.total_rim_impulse_ns += f_j * dt;
                    }
                }

                let lo_env = (-0.5 * ((t_loc - 0.018) / 0.0065).powi(2)).exp()
                    * (1.0 - (-t_loc / 0.004).exp());
                let air_env = if t_loc < 0.0185 {
                    (t_loc / 0.0185).powf(2.1)
                } else {
                    (-(t_loc - 0.0185) / 0.028).exp()
                };
                chick_direct_sample += ch.char_amt
                    * ch.vel_scale
                    * (0.0210 * lo_env * lo_puff + 0.0195 * air_env * air_chk);
            }

            if ch.elapsed_steps < ch.relax_len_steps {
                let rf = 1.0 - 0.45 * (-t_loc / 0.085).exp();
                if rf < relax_factor {
                    relax_factor = rf;
                }
            }
            ch.elapsed_steps += 1;
        }
        self.active_chicks
            .retain(|c| c.elapsed_steps < c.relax_len_steps.max(c.exciter_len_steps));
        (chick_direct_sample, relax_factor)
    }

    /// Zero-allocation, precomputed-`q/v` Safe Rust `F64Optimized` Hi-Hat step.
    fn step_internal_sample_f64_opt(&mut self) -> f64 {
        let n = self.int_clock;
        let dt = self.dt;
        let mt = self.top_basis.len();
        let mb = self.bot_basis.len();
        let nc = self.params.num_rim_points.min(16);
        let choked = self.choke_step.is_some_and(|c| n >= c);
        let use_cy55_chick = self.cfg.pedal_chick_character > 1e-6;
        let use_open_shim = self.cfg.open_shimmer > 1e-6;

        let t_now = (n as f64) * dt;
        let g_n = self.eval_gap_m(t_now);
        let dg_n = if n == 0 {
            (self.eval_gap_m(dt) - g_n) / dt
        } else {
            (g_n - self.prev_gap_m) / dt
        };
        self.prev_gap_m = g_n;

        // 1. Activate scheduled sticks
        while let Some(front) = self.queued_sticks.first() {
            if front.start_step > n {
                break;
            }
            let q = self.queued_sticks.remove(0);
            if q.start_step != n {
                continue;
            }
            let phi_stick =
                self.top_basis
                    .spatial_si(&self.top_bank, q.event.radius_norm, q.event.angle_rad);
            let mut w_imp = 0.0_f64;
            let mut wdot_imp = 0.0_f64;
            for (k, &phi_k) in phi_stick.iter().enumerate().take(mt) {
                let qk = -self.zt_im[k] * self.top_basis.inv_wd[k];
                let vk = self.zt_re[k] + self.top_basis.s_over_wd[k] * self.zt_im[k];
                w_imp += phi_k * qk;
                wdot_imp += phi_k * vk;
            }
            let sp = &self.params.hertz_stick;
            let v0 = sp.max_impact_velocity_m_s * q.event.velocity.powf(sp.velocity_exponent);
            let v_rel0 = (v0 + wdot_imp).max(0.2 * v0);
            let k_h =
                stick_stiffness_for_hardness(q.event.stick_hardness, sp.contact_stiffness_base);
            let mu_h =
                0.75 * (1.0 - sp.restitution_coeff * sp.restitution_coeff) / v_rel0.max(0.05);
            let steps_left = (sp.max_contact_window_ms * 1e-3 * self.fs_int)
                .round_ties_even()
                .max(1.0) as usize;
            self.active_stick = Some(HiHatStickState {
                x_s: w_imp,
                v_s: -v0,
                k_h,
                mu_h,
                phi_stick,
                touched: false,
                steps_left,
            });
        }

        // 2. CY5.5 Pedal Chick onset detection
        if use_cy55_chick {
            if g_n > 0.0028 {
                self.cy55_chick_armed = true;
            }
            if self.cy55_chick_armed && dg_n < -0.14 && g_n <= 0.0018 {
                self.cy55_chick_armed = false;
                self.diag.chick_events_detected += 1;
                let ev_idx = self.chick_event_counter;
                self.chick_event_counter += 1;
                let v_close = (-dg_n).clamp(0.25, 2.2);
                let vel_scale = (v_close / 0.85).powf(0.85);
                let mut rim_hit_times_s = Vec::with_capacity(nc);
                for j in 0..nc {
                    let u_j = 0.5
                        * (event_uniform_signed(self.cfg.chick_seed, ev_idx * 32 + (j as u64), 1)
                            + 1.0);
                    let t_hit = ((j as f64) / ((nc.saturating_sub(1)).max(1) as f64)) * 0.0165
                        + u_j * 0.0018;
                    rim_hit_times_s.push(t_hit);
                }
                self.active_chicks.push(ActivePedalChick {
                    elapsed_steps: 0,
                    exciter_len_steps: (0.140 * self.fs_int).round_ties_even() as usize,
                    relax_len_steps: (0.240 * self.fs_int).round_ties_even() as usize,
                    vel_scale,
                    char_amt: self.cfg.pedal_chick_character.clamp(0.0, 1.2),
                    rim_hit_times_s,
                });
            }
        }

        let need_rim = (g_n < 0.0035) || (dg_n < -0.05) || !self.active_chicks.is_empty();
        let has_stick = self.active_stick.is_some();

        // Precompute q_t/v_t ONCE per step when needed (saves 5x redundant work over 6 rim points!)
        if has_stick || need_rim {
            for k in 0..mt {
                let zi = self.zt_im[k];
                self.qt_buf[k] = -zi * self.top_basis.inv_wd[k];
                self.vt_buf[k] = self.zt_re[k] + self.top_basis.s_over_wd[k] * zi;
            }
        }
        if need_rim {
            for k in 0..mb {
                let zi = self.zb_im[k];
                self.qb_buf[k] = -zi * self.bot_basis.inv_wd[k];
                self.vb_buf[k] = self.zb_re[k] + self.bot_basis.s_over_wd[k] * zi;
            }
        }

        // 3. Stick contact (zero Vec clone!)
        let mut f_stick = 0.0_f64;
        let mut stick_separated = false;
        if let Some(st) = &mut self.active_stick {
            let w_st = dot_chunked_f64(&st.phi_stick, &self.qt_buf);
            let wdot_st = dot_chunked_f64(&st.phi_stick, &self.vt_buf);
            let alpha_s = w_st - st.x_s;
            let alpha_s_dot = wdot_st - st.v_s;
            if alpha_s > 0.0 {
                let f_raw = st.k_h * alpha_s.powf(1.5) * (1.0 + st.mu_h * alpha_s_dot);
                f_stick = f_raw.max(0.0);
            }
            if f_stick > 0.0 {
                st.touched = true;
                if f_stick > self.diag.peak_stick_force_n {
                    self.diag.peak_stick_force_n = f_stick;
                }
                self.diag.total_stick_impulse_ns += f_stick * dt;
            }
            if f_stick < self.diag.min_stick_force_n {
                self.diag.min_stick_force_n = f_stick;
            }
            st.v_s += (f_stick / self.params.hertz_stick.stick_mass_kg) * dt;
            st.x_s += st.v_s * dt;
            st.steps_left = st.steps_left.saturating_sub(1);
            stick_separated = (st.touched
                && (st.x_s - w_st) > self.params.hertz_stick.clearance_m
                && st.v_s > wdot_st)
                || st.steps_left == 0;
        }

        // 4. Multi-point rim contact (stack array, zero heap alloc!)
        let mut f_rim_tot = [0.0_f64; 16];
        let mut any_rim_force = false;
        if need_rim {
            let g_eff = g_n.max(0.0);
            let mut trigger_legacy_chick = false;
            if !use_cy55_chick {
                if dg_n < -0.15 && g_n <= 0.0004 && !self.legacy_chick_triggered {
                    trigger_legacy_chick = true;
                    self.legacy_chick_triggered = true;
                    self.diag.chick_events_detected += 1;
                } else if g_n > 0.002 {
                    self.legacy_chick_triggered = false;
                }
            }
            for (j, f_rim_slot) in f_rim_tot.iter_mut().enumerate().take(nc) {
                let wt = dot_chunked_f64(&self.phi_rim_t[j], &self.qt_buf);
                let wdt = dot_chunked_f64(&self.phi_rim_t[j], &self.vt_buf);
                let wb = dot_chunked_f64(&self.phi_rim_b[j], &self.qb_buf);
                let wdb = dot_chunked_f64(&self.phi_rim_b[j], &self.vb_buf);
                let mut delta = wb - (wt + g_eff + self.rim_tilt_offset[j]);
                let delta_dot = wdb - (wdt + dg_n);
                if trigger_legacy_chick {
                    let chick_speed = dg_n.abs().min(2.5);
                    let chick_delta =
                        (0.00018 * chick_speed - self.rim_tilt_offset[j] * 0.4).max(0.0);
                    if chick_delta > delta {
                        delta = chick_delta;
                    }
                }
                if delta > 0.0 {
                    let f_raw = (self.params.rim_stiffness_k_hh
                        * delta.powf(1.5)
                        * (1.0 + self.params.rim_damping_coeff * delta_dot).max(0.0))
                    .min(450.0);
                    *f_rim_slot = f_raw;
                    any_rim_force = true;
                    if f_raw > 0.05 && !self.rim_in_contact[j] {
                        self.diag.total_rim_impacts += 1;
                    }
                    self.rim_in_contact[j] = f_raw > 0.05;
                    if f_raw > self.diag.peak_rim_force_n {
                        self.diag.peak_rim_force_n = f_raw;
                    }
                    if f_raw < self.diag.min_rim_force_n {
                        self.diag.min_rim_force_n = f_raw;
                    }
                    self.diag.total_rim_impulse_ns += f_raw * dt;
                } else {
                    self.rim_in_contact[j] = false;
                }
            }
        }

        let (chick_direct_sample, relax_factor) =
            self.advance_active_chicks(&mut f_rim_tot, &mut any_rim_force);

        // 5. Damping multiplier
        let g_air_scale = self.params.air_cavity_gap_mm * 1e-3;
        let g_closed_scale = self.params.closed_gap_scale_mm * 1e-3;
        let mut extra_damp = 0.0_f64;
        if g_n < g_air_scale {
            let w_air = (1.0 - g_n.max(0.0) / g_air_scale).max(0.0);
            extra_damp += self.params.air_cavity_damping_1_s * w_air * w_air;
        }
        if g_n < g_closed_scale {
            let clamp_frac = 1.0 / (1.0 + ((g_n - 0.00005) / (0.25 * g_closed_scale)).exp());
            extra_damp += self.params.closed_extra_damping_1_s * clamp_frac * relax_factor;
        }
        let mut damp_mult = if extra_damp > 0.0 {
            (-extra_damp * dt).exp()
        } else {
            1.0
        };
        if choked {
            damp_mult *= self.choke_decay_mult;
        }

        // 6. Open-Hi-Hat Givens diffusion
        if use_open_shim && g_n > 0.005 && !choked && n.is_multiple_of(96) {
            let zt_sq = dot_chunked_f64(&self.zt_re, &self.zt_re)
                + dot_chunked_f64(&self.zt_im, &self.zt_im);
            let zt_rms = zt_sq.sqrt();
            if zt_rms > 1e-6 {
                let off = ((n / 96) & 1) as usize;
                let npairs = mt.saturating_sub(off) / 2;
                let ang_scale = 0.035 * self.cfg.open_shimmer * (zt_rms / 0.05).min(1.0);
                for p in 0..npairs {
                    let ia = off + 2 * p;
                    let ib = ia + 1;
                    let th = ang_scale * self.rng_open.next_normal_f64();
                    let (s, c) = th.sin_cos();
                    let (zar, zai) = (self.zt_re[ia], self.zt_im[ia]);
                    let (zbr, zbi) = (self.zt_re[ib], self.zt_im[ib]);
                    self.zt_re[ia] = c * zar - s * zbr;
                    self.zt_im[ia] = c * zai - s * zbi;
                    self.zt_re[ib] = s * zar + c * zbr;
                    self.zt_im[ib] = s * zai + c * zbi;
                }
            }
        }

        // 7. Fused Top & Bottom modal state update + readout (zero heap alloc!)
        let has_t_force = f_stick > 0.0 || any_rim_force;
        if has_t_force {
            self.drive_t_buf.fill(0.0);
            if f_stick > 0.0 {
                if let Some(st) = &self.active_stick {
                    for (dst, &phi) in self.drive_t_buf.iter_mut().zip(&st.phi_stick) {
                        *dst -= phi * f_stick;
                    }
                }
            }
            if any_rim_force {
                for (j, &fr) in f_rim_tot.iter().enumerate().take(nc) {
                    if fr != 0.0 {
                        for (dst, &phi) in self.drive_t_buf.iter_mut().zip(&self.phi_rim_t[j]) {
                            *dst += fr * phi;
                        }
                    }
                }
            }
        }
        if stick_separated {
            self.active_stick = None;
        }

        let mut y_t = 0.0_f64;
        if has_t_force {
            for k in 0..mt {
                let zr = self.zt_re[k];
                let zi = self.zt_im[k];
                let ar = self.top_basis.a_re[k] * damp_mult;
                let ai = self.top_basis.a_im[k] * damp_mult;
                let fk = self.drive_t_buf[k];
                let nr = ar * zr - ai * zi + self.top_basis.b_re[k] * fk;
                let ni = ar * zi + ai * zr + self.top_basis.b_im[k] * fk;
                self.zt_re[k] = nr;
                self.zt_im[k] = ni;
                y_t += self.top_basis.g_re[k] * nr - self.top_basis.g_im[k] * ni;
            }
        } else {
            for k in 0..mt {
                let zr = self.zt_re[k];
                let zi = self.zt_im[k];
                let ar = self.top_basis.a_re[k] * damp_mult;
                let ai = self.top_basis.a_im[k] * damp_mult;
                let nr = ar * zr - ai * zi;
                let ni = ar * zi + ai * zr;
                self.zt_re[k] = nr;
                self.zt_im[k] = ni;
                y_t += self.top_basis.g_re[k] * nr - self.top_basis.g_im[k] * ni;
            }
        }

        let mut y_b = 0.0_f64;
        if any_rim_force {
            self.drive_b_buf.fill(0.0);
            for (j, &fr) in f_rim_tot.iter().enumerate().take(nc) {
                if fr != 0.0 {
                    for (dst, &phi) in self.drive_b_buf.iter_mut().zip(&self.phi_rim_b[j]) {
                        *dst -= fr * phi;
                    }
                }
            }
            for k in 0..mb {
                let zr = self.zb_re[k];
                let zi = self.zb_im[k];
                let ar = self.bot_basis.a_re[k] * damp_mult;
                let ai = self.bot_basis.a_im[k] * damp_mult;
                let fk = self.drive_b_buf[k];
                let nr = ar * zr - ai * zi + self.bot_basis.b_re[k] * fk;
                let ni = ar * zi + ai * zr + self.bot_basis.b_im[k] * fk;
                self.zb_re[k] = nr;
                self.zb_im[k] = ni;
                y_b += self.bot_basis.g_re[k] * nr - self.bot_basis.g_im[k] * ni;
            }
        } else {
            for k in 0..mb {
                let zr = self.zb_re[k];
                let zi = self.zb_im[k];
                let ar = self.bot_basis.a_re[k] * damp_mult;
                let ai = self.bot_basis.a_im[k] * damp_mult;
                let nr = ar * zr - ai * zi;
                let ni = ar * zi + ai * zr;
                self.zb_re[k] = nr;
                self.zb_im[k] = ni;
                y_b += self.bot_basis.g_re[k] * nr - self.bot_basis.g_im[k] * ni;
            }
        }

        let mut y_tot = y_t + y_b;
        if use_cy55_chick && !choked {
            y_tot += chick_direct_sample;
        }
        if use_open_shim {
            let os_raw =
                self.sos_open.process(self.rng_open.next_normal_f64()) * self.sos_open_scale;
            if g_n > 0.005 && !choked {
                let mut hi_sq = 0.0_f64;
                for k in 0..mt {
                    if self.top_basis.hi_mask[k] {
                        hi_sq += self.zt_re[k] * self.zt_re[k] + self.zt_im[k] * self.zt_im[k];
                    }
                }
                let hi_rms = hi_sq.sqrt();
                if hi_rms > 1e-6 {
                    y_tot += 0.0030 * self.cfg.open_shimmer * (hi_rms / 0.03).min(1.2) * os_raw;
                }
            }
        }

        self.int_clock = n + 1;
        y_tot
    }

    /// Safe Rust SIMD-friendly `F32` Dual-Shell Hi-Hat step (f32 modal bank + f64 Hertz contact).
    fn step_internal_sample_f32(&mut self) -> f64 {
        let n = self.int_clock;
        let dt = self.dt;
        let mt = self.top_basis.len();
        let mb = self.bot_basis.len();
        let nc = self.params.num_rim_points.min(16);
        let choked = self.choke_step.is_some_and(|c| n >= c);
        let use_cy55_chick = self.cfg.pedal_chick_character > 1e-6;
        let use_open_shim = self.cfg.open_shimmer > 1e-6;

        let t_now = (n as f64) * dt;
        let g_n = self.eval_gap_m(t_now);
        let dg_n = if n == 0 {
            (self.eval_gap_m(dt) - g_n) / dt
        } else {
            (g_n - self.prev_gap_m) / dt
        };
        self.prev_gap_m = g_n;

        // 1. Activate scheduled sticks
        while let Some(front) = self.queued_sticks.first() {
            if front.start_step > n {
                break;
            }
            let q = self.queued_sticks.remove(0);
            if q.start_step != n {
                continue;
            }
            let phi_stick =
                self.top_basis
                    .spatial_si(&self.top_bank, q.event.radius_norm, q.event.angle_rad);
            let mut w_imp = 0.0_f64;
            let mut wdot_imp = 0.0_f64;
            for (k, &phi_k) in phi_stick.iter().enumerate().take(mt) {
                let zr = self.zt_re_f32[k] as f64;
                let zi = self.zt_im_f32[k] as f64;
                let qk = -zi * self.top_basis.inv_wd[k];
                let vk = zr + self.top_basis.s_over_wd[k] * zi;
                w_imp += phi_k * qk;
                wdot_imp += phi_k * vk;
            }
            let sp = &self.params.hertz_stick;
            let v0 = sp.max_impact_velocity_m_s * q.event.velocity.powf(sp.velocity_exponent);
            let v_rel0 = (v0 + wdot_imp).max(0.2 * v0);
            let k_h =
                stick_stiffness_for_hardness(q.event.stick_hardness, sp.contact_stiffness_base);
            let mu_h =
                0.75 * (1.0 - sp.restitution_coeff * sp.restitution_coeff) / v_rel0.max(0.05);
            let steps_left = (sp.max_contact_window_ms * 1e-3 * self.fs_int)
                .round_ties_even()
                .max(1.0) as usize;
            self.active_stick = Some(HiHatStickState {
                x_s: w_imp,
                v_s: -v0,
                k_h,
                mu_h,
                phi_stick,
                touched: false,
                steps_left,
            });
        }

        // 2. CY5.5 Pedal Chick onset detection
        if use_cy55_chick {
            if g_n > 0.0028 {
                self.cy55_chick_armed = true;
            }
            if self.cy55_chick_armed && dg_n < -0.14 && g_n <= 0.0018 {
                self.cy55_chick_armed = false;
                self.diag.chick_events_detected += 1;
                let ev_idx = self.chick_event_counter;
                self.chick_event_counter += 1;
                let v_close = (-dg_n).clamp(0.25, 2.2);
                let vel_scale = (v_close / 0.85).powf(0.85);
                let mut rim_hit_times_s = Vec::with_capacity(nc);
                for j in 0..nc {
                    let u_j = 0.5
                        * (event_uniform_signed(self.cfg.chick_seed, ev_idx * 32 + (j as u64), 1)
                            + 1.0);
                    let t_hit = ((j as f64) / ((nc.saturating_sub(1)).max(1) as f64)) * 0.0165
                        + u_j * 0.0018;
                    rim_hit_times_s.push(t_hit);
                }
                self.active_chicks.push(ActivePedalChick {
                    elapsed_steps: 0,
                    exciter_len_steps: (0.140 * self.fs_int).round_ties_even() as usize,
                    relax_len_steps: (0.240 * self.fs_int).round_ties_even() as usize,
                    vel_scale,
                    char_amt: self.cfg.pedal_chick_character.clamp(0.0, 1.2),
                    rim_hit_times_s,
                });
            }
        }

        let need_rim = (g_n < 0.0035) || (dg_n < -0.05) || !self.active_chicks.is_empty();
        let has_stick = self.active_stick.is_some();

        if has_stick || need_rim {
            // Check modal spans once so the independent projections can vectorize.
            let re = &self.zt_re_f32[..mt];
            let im = &self.zt_im_f32[..mt];
            let inv = &self.inv_wd_t_f32[..mt];
            let ratio = &self.s_over_wd_t_f32[..mt];
            let q = &mut self.qt_buf_f32[..mt];
            let v = &mut self.vt_buf_f32[..mt];
            for k in 0..mt {
                let zi = im[k];
                q[k] = -zi * inv[k];
                v[k] = re[k] + ratio[k] * zi;
            }
        }
        if need_rim {
            // Check modal spans once so the independent projections can vectorize.
            let re = &self.zb_re_f32[..mb];
            let im = &self.zb_im_f32[..mb];
            let inv = &self.inv_wd_b_f32[..mb];
            let ratio = &self.s_over_wd_b_f32[..mb];
            let q = &mut self.qb_buf_f32[..mb];
            let v = &mut self.vb_buf_f32[..mb];
            for k in 0..mb {
                let zi = im[k];
                q[k] = -zi * inv[k];
                v[k] = re[k] + ratio[k] * zi;
            }
        }

        // 3. Hertz stick contact in f64
        let mut f_stick = 0.0_f64;
        let mut stick_separated = false;
        if let Some(st) = &mut self.active_stick {
            let mut w_st = 0.0_f64;
            let mut wdot_st = 0.0_f64;
            for k in 0..mt {
                let p = st.phi_stick[k];
                w_st += p * (self.qt_buf_f32[k] as f64);
                wdot_st += p * (self.vt_buf_f32[k] as f64);
            }
            let alpha_s = w_st - st.x_s;
            let alpha_s_dot = wdot_st - st.v_s;
            if alpha_s > 0.0 {
                let f_raw = st.k_h * alpha_s.powf(1.5) * (1.0 + st.mu_h * alpha_s_dot);
                f_stick = f_raw.max(0.0);
            }
            if f_stick > 0.0 {
                st.touched = true;
                if f_stick > self.diag.peak_stick_force_n {
                    self.diag.peak_stick_force_n = f_stick;
                }
                self.diag.total_stick_impulse_ns += f_stick * dt;
            }
            if f_stick < self.diag.min_stick_force_n {
                self.diag.min_stick_force_n = f_stick;
            }
            st.v_s += (f_stick / self.params.hertz_stick.stick_mass_kg) * dt;
            st.x_s += st.v_s * dt;
            st.steps_left = st.steps_left.saturating_sub(1);
            stick_separated = (st.touched
                && (st.x_s - w_st) > self.params.hertz_stick.clearance_m
                && st.v_s > wdot_st)
                || st.steps_left == 0;
        }

        // 4. Multi-point rim contact (f32 SIMD dot products -> f64 Hertz law!)
        let mut f_rim_tot = [0.0_f64; 16];
        let mut any_rim_force = false;
        if need_rim {
            let g_eff = g_n.max(0.0);
            let mut trigger_legacy_chick = false;
            if !use_cy55_chick {
                if dg_n < -0.15 && g_n <= 0.0004 && !self.legacy_chick_triggered {
                    trigger_legacy_chick = true;
                    self.legacy_chick_triggered = true;
                    self.diag.chick_events_detected += 1;
                } else if g_n > 0.002 {
                    self.legacy_chick_triggered = false;
                }
            }
            for (j, f_rim_slot) in f_rim_tot.iter_mut().enumerate().take(nc) {
                let wt = dot_chunked_f32(&self.phi_rim_t_f32[j], &self.qt_buf_f32) as f64;
                let wdt = dot_chunked_f32(&self.phi_rim_t_f32[j], &self.vt_buf_f32) as f64;
                let wb = dot_chunked_f32(&self.phi_rim_b_f32[j], &self.qb_buf_f32) as f64;
                let wdb = dot_chunked_f32(&self.phi_rim_b_f32[j], &self.vb_buf_f32) as f64;
                let mut delta = wb - (wt + g_eff + self.rim_tilt_offset[j]);
                let delta_dot = wdb - (wdt + dg_n);
                if trigger_legacy_chick {
                    let chick_speed = dg_n.abs().min(2.5);
                    let chick_delta =
                        (0.00018 * chick_speed - self.rim_tilt_offset[j] * 0.4).max(0.0);
                    if chick_delta > delta {
                        delta = chick_delta;
                    }
                }
                if delta > 0.0 {
                    let f_raw = (self.params.rim_stiffness_k_hh
                        * delta.powf(1.5)
                        * (1.0 + self.params.rim_damping_coeff * delta_dot).max(0.0))
                    .min(450.0);
                    *f_rim_slot = f_raw;
                    any_rim_force = true;
                    if f_raw > 0.05 && !self.rim_in_contact[j] {
                        self.diag.total_rim_impacts += 1;
                    }
                    self.rim_in_contact[j] = f_raw > 0.05;
                    if f_raw > self.diag.peak_rim_force_n {
                        self.diag.peak_rim_force_n = f_raw;
                    }
                    if f_raw < self.diag.min_rim_force_n {
                        self.diag.min_rim_force_n = f_raw;
                    }
                    self.diag.total_rim_impulse_ns += f_raw * dt;
                } else {
                    self.rim_in_contact[j] = false;
                }
            }
        }

        let (chick_direct_sample, relax_factor) =
            self.advance_active_chicks(&mut f_rim_tot, &mut any_rim_force);

        // 5. Damping multiplier
        let g_air_scale = self.params.air_cavity_gap_mm * 1e-3;
        let g_closed_scale = self.params.closed_gap_scale_mm * 1e-3;
        let mut extra_damp = 0.0_f64;
        if g_n < g_air_scale {
            let w_air = (1.0 - g_n.max(0.0) / g_air_scale).max(0.0);
            extra_damp += self.params.air_cavity_damping_1_s * w_air * w_air;
        }
        if g_n < g_closed_scale {
            let clamp_frac = 1.0 / (1.0 + ((g_n - 0.00005) / (0.25 * g_closed_scale)).exp());
            extra_damp += self.params.closed_extra_damping_1_s * clamp_frac * relax_factor;
        }
        let mut damp_mult = if extra_damp > 0.0 {
            (-extra_damp * dt).exp()
        } else {
            1.0
        };
        if choked {
            damp_mult *= self.choke_decay_mult;
        }
        let damp_f32 = damp_mult as f32;

        // 6. Open-Hi-Hat Givens diffusion
        if use_open_shim && g_n > 0.005 && !choked && n.is_multiple_of(96) {
            let zt_sq = dot_chunked_f32(&self.zt_re_f32, &self.zt_re_f32)
                + dot_chunked_f32(&self.zt_im_f32, &self.zt_im_f32);
            let zt_rms = (zt_sq as f64).sqrt();
            if zt_rms > 1e-6 {
                let off = ((n / 96) & 1) as usize;
                let npairs = mt.saturating_sub(off) / 2;
                let ang_scale = 0.035 * self.cfg.open_shimmer * (zt_rms / 0.05).min(1.0);
                for p in 0..npairs {
                    let ia = off + 2 * p;
                    let ib = ia + 1;
                    let th = ang_scale * self.rng_open.next_normal_f64();
                    let (s, c) = (th.sin() as f32, th.cos() as f32);
                    let (zar, zai) = (self.zt_re_f32[ia], self.zt_im_f32[ia]);
                    let (zbr, zbi) = (self.zt_re_f32[ib], self.zt_im_f32[ib]);
                    self.zt_re_f32[ia] = c * zar - s * zbr;
                    self.zt_im_f32[ia] = c * zai - s * zbi;
                    self.zt_re_f32[ib] = s * zar + c * zbr;
                    self.zt_im_f32[ib] = s * zai + c * zbi;
                }
            }
        }

        // 7. Fused SIMD f32 modal state update + readout
        let has_t_force = f_stick > 0.0 || any_rim_force;
        if has_t_force {
            self.drive_t_f32.fill(0.0);
            if f_stick > 0.0 {
                if let Some(st) = &self.active_stick {
                    let fs = f_stick as f32;
                    for (dst, &phi) in self.drive_t_f32.iter_mut().zip(&st.phi_stick) {
                        *dst -= (phi as f32) * fs;
                    }
                }
            }
            if any_rim_force {
                for (j, &fr) in f_rim_tot.iter().enumerate().take(nc) {
                    if fr != 0.0 {
                        let fr32 = fr as f32;
                        for (dst, &phi) in self.drive_t_f32.iter_mut().zip(&self.phi_rim_t_f32[j]) {
                            *dst += fr32 * phi;
                        }
                    }
                }
            }
        }
        if stick_separated {
            self.active_stick = None;
        }

        let y_t = modal_step_readout_f32(
            &mut self.zt_re_f32,
            &mut self.zt_im_f32,
            &self.a_t_re_f32,
            &self.a_t_im_f32,
            &self.b_t_re_f32,
            &self.b_t_im_f32,
            &self.g_t_re_f32,
            &self.g_t_im_f32,
            damp_f32,
            if has_t_force {
                Some(&self.drive_t_f32)
            } else {
                None
            },
        ) as f64;

        if any_rim_force {
            self.drive_b_f32.fill(0.0);
            for (j, &fr) in f_rim_tot.iter().enumerate().take(nc) {
                if fr != 0.0 {
                    let fr32 = fr as f32;
                    for (dst, &phi) in self.drive_b_f32.iter_mut().zip(&self.phi_rim_b_f32[j]) {
                        *dst -= fr32 * phi;
                    }
                }
            }
        }
        let y_b = modal_step_readout_f32(
            &mut self.zb_re_f32,
            &mut self.zb_im_f32,
            &self.a_b_re_f32,
            &self.a_b_im_f32,
            &self.b_b_re_f32,
            &self.b_b_im_f32,
            &self.g_b_re_f32,
            &self.g_b_im_f32,
            damp_f32,
            if any_rim_force {
                Some(&self.drive_b_f32)
            } else {
                None
            },
        ) as f64;

        let mut y_tot = y_t + y_b;
        if use_cy55_chick && !choked {
            y_tot += chick_direct_sample;
        }
        if use_open_shim {
            let os_raw =
                self.sos_open.process(self.rng_open.next_normal_f64()) * self.sos_open_scale;
            if g_n > 0.005 && !choked {
                let mut hi_sq = 0.0_f32;
                for k in 0..mt {
                    if self.top_basis.hi_mask[k] {
                        hi_sq += self.zt_re_f32[k] * self.zt_re_f32[k]
                            + self.zt_im_f32[k] * self.zt_im_f32[k];
                    }
                }
                let hi_rms = (hi_sq as f64).sqrt();
                if hi_rms > 1e-6 {
                    y_tot += 0.0030 * self.cfg.open_shimmer * (hi_rms / 0.03).min(1.2) * os_raw;
                }
            }
        }

        self.int_clock = n + 1;
        y_tot
    }
}
