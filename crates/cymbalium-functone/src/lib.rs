//! Functone WASM Plugin ABI v1 Adapter for Cymbalium (CY7a).
//!
//! Safety Contract:
//! - `cymbalium-core`, `cymbalium-cli`, `abi.rs`, and `assets.rs` are strictly
//!   `#![forbid(unsafe_code)]`.
//! - `unsafe` in this crate is confined strictly to the 7 `extern "C"` Functone ABI v1 exports
//!   and the bounded guest heap allocator (`functone_alloc` / `functone_dealloc`) required by
//!   `wasm32-unknown-unknown` Core WebAssembly.
//! - Zero external crate dependencies, zero imports, zero filesystem / WASI / clock / network access.
//!
//! CY7a ABI v1 Note-Level Constraints (documented explicitly):
//! - Each Note creates an independent Cymbalium instance; ringing state is NOT shared across Notes.
//! - `context.frequency_hz` is intentionally NOT used to retune physical cymbal eigenfrequencies.
//! - `context.velocity` maps directly to strike velocity in `[0.0, 1.0]`.
//! - Hi-Hat supports static single-hit states (`closed` / `half_open` / `open`), NOT continuous
//!   pedal trajectories or pedal-chick sweeps across Notes.
//! - Continuous hand choke across Notes, external audio excitation, and cross-Note nonlinear
//!   coupling are deferred to CY7b+.

pub mod abi;
pub mod assets;

use std::alloc::{alloc, dealloc, Layout};
use std::collections::BTreeMap;
use std::slice;
use std::sync::Mutex;

use abi::{
    decode_create_request, decode_destroy_request, decode_parameters_with, decode_process_request,
    quantize_q4_28, Param, ParamValue, StatusV1, VoiceContextV1, ABI_VERSION_V1,
    CREATE_REQUEST_V1_BYTES, DESTROY_REQUEST_V1_BYTES, MAX_PROCESS_BLOCK_FRAMES,
    PROCESS_REQUEST_V1_BYTES,
};
use assets::{default_preset_id, load_embedded_preset, LoadedPreset};
use cymbalium_core::{
    ComputeBackend, CymbalEngine, CymbalEngineConfig, HiHatConfig, HiHatEngine, MalletMode,
    MalletParams, PedalControlPoint, QualityTier, SizzleConfig, SizzleMode, SizzleType,
    StochasticConfig, StrikeEvent, StrikeModel,
};

/// Maximum single allocation permitted from the Host (`16 MiB`).
const MAX_HOST_ALLOC_BYTES: usize = 16 * 1024 * 1024;
/// Maximum simultaneous live Host allocations.
const MAX_HOST_ALLOCS: usize = 256;

/// Resolved static plugin configuration (immutable for a Voice instance's lifetime).
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedConfig {
    pub preset_id: String,
    pub backend: ComputeBackend,
    pub quality: QualityTier,
    pub strike_position: f64,
    pub strike_angle: f64,
    pub stick_hardness: f64,
    pub exciter: String,
    pub stochastic_amount: f64,
    pub modal_drift: f64,
    pub shimmer: f64,
    pub sizzle_type: String,
    pub sizzle_amount: f64,
    pub seed_override: i64,
    pub hihat_state: String,
    pub gain: f64,
}

fn default_position_for(preset_id: &str) -> f64 {
    if preset_id.contains("crash") {
        0.93
    } else if preset_id.contains("hihat") {
        0.78
    } else {
        0.62
    }
}

pub fn parse_and_validate_config(
    params: &[Param],
    context: &VoiceContextV1,
) -> Result<ResolvedConfig, StatusV1> {
    // Sample rate & mono contract checks (CY6/ABI v1).
    if !(8_000..=384_000).contains(&context.sample_rate) || context.channel_count != 1 {
        return Err(StatusV1::Unsupported);
    }
    if !context.velocity.is_finite() || !(0.0..=1.0).contains(&context.velocity) {
        return Err(StatusV1::InvalidRequest);
    }

    let mut preset_id = default_preset_id().to_string();
    let mut backend = ComputeBackend::F32;
    let mut quality = QualityTier::Standard;
    let mut strike_position: Option<f64> = None;
    let mut strike_angle = 0.0_f64;
    let mut stick_hardness = 0.65_f64;
    let mut exciter = "stick".to_string();
    let mut stochastic_amount = 0.0_f64;
    let mut modal_drift = 0.0_f64;
    let mut shimmer = 0.0_f64;
    let mut sizzle_type = "off".to_string();
    let mut sizzle_amount = 0.0_f64;
    let mut seed_override = 0_i64;
    let mut hihat_state = "closed".to_string();
    let mut gain = 1.0_f64;

    for p in params {
        match (p.id.as_str(), &p.value) {
            ("preset", ParamValue::String(s)) => preset_id = s.clone(),
            ("backend", ParamValue::String(s)) => {
                backend = ComputeBackend::parse(s).map_err(|_| StatusV1::InvalidRequest)?;
            }
            ("quality", ParamValue::String(s)) => {
                quality = QualityTier::parse(s).map_err(|_| StatusV1::InvalidRequest)?;
            }
            ("strike_position", ParamValue::F64(v)) => {
                if !v.is_finite() || !(0.08..=0.98).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                strike_position = Some(*v);
            }
            ("strike_angle", ParamValue::F64(v)) => {
                if !v.is_finite() || !(-std::f64::consts::TAU..=std::f64::consts::TAU).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                strike_angle = *v;
            }
            ("stick_hardness", ParamValue::F64(v)) => {
                if !v.is_finite() || !(0.05..=1.0).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                stick_hardness = *v;
            }
            ("exciter", ParamValue::String(s)) => match s.as_str() {
                "stick" | "mallet-soft" | "mallet-medium" | "mallet-hard" | "mallet-pulse" => {
                    exciter = s.clone();
                }
                _ => return Err(StatusV1::InvalidRequest),
            },
            ("stochastic_amount", ParamValue::F64(v)) => {
                if !v.is_finite() || !(0.0..=1.5).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                stochastic_amount = *v;
            }
            ("modal_drift", ParamValue::F64(v)) => {
                if !v.is_finite() || !(0.0..=1.5).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                modal_drift = *v;
            }
            ("shimmer", ParamValue::F64(v)) => {
                if !v.is_finite() || !(0.0..=1.5).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                shimmer = *v;
            }
            ("sizzle_type", ParamValue::String(s)) => match s.as_str() {
                "off" | "rivet" | "chain" => sizzle_type = s.clone(),
                _ => return Err(StatusV1::InvalidRequest),
            },
            ("sizzle_amount", ParamValue::F64(v)) => {
                if !v.is_finite() || !(0.0..=1.0).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                sizzle_amount = *v;
            }
            ("seed", ParamValue::I64(v)) => {
                if *v < 0 {
                    return Err(StatusV1::InvalidRequest);
                }
                seed_override = *v;
            }
            ("hihat_state", ParamValue::String(s)) => match s.as_str() {
                "closed" | "half_open" | "open" => hihat_state = s.clone(),
                _ => return Err(StatusV1::InvalidRequest),
            },
            ("gain", ParamValue::F64(v)) => {
                if !v.is_finite() || !(0.01..=4.0).contains(v) {
                    return Err(StatusV1::InvalidRequest);
                }
                gain = *v;
            }
            _ => return Err(StatusV1::InvalidRequest),
        }
    }

    if !assets::available_presets().contains(&preset_id.as_str()) {
        return Err(StatusV1::InvalidRequest);
    }

    let pos = strike_position.unwrap_or_else(|| default_position_for(&preset_id));
    Ok(ResolvedConfig {
        preset_id,
        backend,
        quality,
        strike_position: pos,
        strike_angle,
        stick_hardness,
        exciter,
        stochastic_amount,
        modal_drift,
        shimmer,
        sizzle_type,
        sizzle_amount,
        seed_override,
        hihat_state,
        gain,
    })
}

fn effective_seed(context: &VoiceContextV1, cfg: &ResolvedConfig) -> u64 {
    if cfg.seed_override == 0 {
        context.seed
    } else {
        context.seed ^ (cfg.seed_override as u64)
    }
}

enum EngineVariant {
    Single(Box<CymbalEngine>),
    HiHat(Box<HiHatEngine>),
}

/// Opaque per-Voice instance held across sequential `functone_process` calls.
pub struct PluginState {
    config: ResolvedConfig,
    context: VoiceContextV1,
    next_frame: u64,
    engine: EngineVariant,
    scratch_f64: Vec<f64>,
}

impl std::fmt::Debug for PluginState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginState")
            .field("preset_id", &self.config.preset_id)
            .field("next_frame", &self.next_frame)
            .finish()
    }
}

impl PluginState {
    pub fn create(context: VoiceContextV1, params: &[Param]) -> Result<Self, StatusV1> {
        let cfg = parse_and_validate_config(params, &context)?;
        let loaded = load_embedded_preset(&cfg.preset_id).map_err(|_| StatusV1::InvalidRequest)?;
        let seed = effective_seed(&context, &cfg);

        let ev = StrikeEvent::new(
            0.0,
            cfg.strike_position,
            cfg.strike_angle,
            context.velocity,
            cfg.stick_hardness,
            None,
        )
        .map_err(|_| StatusV1::InvalidRequest)?;

        let engine = match loaded {
            LoadedPreset::Single(preset) => {
                let mut ecfg = CymbalEngineConfig::new(context.sample_rate, cfg.quality);
                ecfg.backend = cfg.backend;

                match cfg.exciter.as_str() {
                    "stick" => {}
                    "mallet-soft" => {
                        ecfg.strike_model = Some(StrikeModel::MalletHertz);
                        ecfg.mallet = Some(MalletParams::soft_felt(MalletMode::Hertz));
                    }
                    "mallet-medium" => {
                        ecfg.strike_model = Some(StrikeModel::MalletHertz);
                        ecfg.mallet = Some(MalletParams::medium_felt(MalletMode::Hertz));
                    }
                    "mallet-hard" => {
                        ecfg.strike_model = Some(StrikeModel::MalletHertz);
                        ecfg.mallet = Some(MalletParams::hard_rubber(MalletMode::Hertz));
                    }
                    "mallet-pulse" => {
                        ecfg.strike_model = Some(StrikeModel::MalletSmoothPulse);
                        ecfg.mallet = Some(MalletParams::soft_felt(MalletMode::SmoothPulse));
                    }
                    _ => return Err(StatusV1::InvalidRequest),
                }

                // Stochastic DSP configuration (only enabled when any knob > 0).
                if cfg.stochastic_amount > 1e-9 || cfg.modal_drift > 1e-9 || cfg.shimmer > 1e-9 {
                    let mut sc = StochasticConfig::medium();
                    sc.enabled = true;
                    sc.randomness = 1.0;
                    sc.excitation_noise = 0.40 * cfg.stochastic_amount;
                    sc.strike_variation = 0.45 * cfg.stochastic_amount;
                    sc.modal_diffusion = 0.65 * cfg.stochastic_amount;
                    sc.modal_drift = cfg.modal_drift;
                    if cfg.stochastic_amount <= 1e-9 && cfg.modal_drift > 1e-9 {
                        sc.drift_shared_fraction = 0.0; // Independent OU drift
                    }
                    sc.shimmer = cfg.shimmer;
                    sc.instrument_seed = seed.wrapping_add(101);
                    sc.performance_seed = seed.wrapping_add(202);
                    sc.noise_seed = seed.wrapping_add(303);
                    ecfg.stochastic = sc;
                }

                // Optional passive Sizzle add-on.
                if cfg.sizzle_type != "off" && cfg.sizzle_amount > 1e-9 {
                    let stype = match cfg.sizzle_type.as_str() {
                        "rivet" => SizzleType::Rivet,
                        "chain" => SizzleType::Chain,
                        _ => return Err(StatusV1::InvalidRequest),
                    };
                    let mut sz = SizzleConfig::rivet_medium(seed.wrapping_add(505));
                    sz.enabled = true;
                    sz.sizzle_type = stype;
                    sz.sizzle_mode = SizzleMode::Hybrid;
                    sz.sizzle_amount = cfg.sizzle_amount;
                    ecfg.sizzle = sz;
                }

                let mut eng =
                    CymbalEngine::new(&preset, ecfg).map_err(|_| StatusV1::Unsupported)?;
                eng.schedule_strike(&ev)
                    .map_err(|_| StatusV1::PluginError)?;
                EngineVariant::Single(Box::new(eng))
            }
            LoadedPreset::HiHat(hh_preset) => {
                if cfg.quality == QualityTier::Full {
                    return Err(StatusV1::Unsupported);
                }
                let gap_mm = match cfg.hihat_state.as_str() {
                    "closed" => -0.18,
                    "half_open" => 0.60,
                    "open" => 14.0,
                    _ => return Err(StatusV1::InvalidRequest),
                };
                let mut hcfg = HiHatConfig::new(context.sample_rate);
                hcfg.backend = cfg.backend;
                hcfg.chick_seed = seed.wrapping_add(707);
                hcfg.open_shimmer = cfg.shimmer.min(1.0);

                let mut eng =
                    HiHatEngine::new(&hh_preset, hcfg).map_err(|_| StatusV1::Unsupported)?;
                let pt = PedalControlPoint::new(0.0, gap_mm).map_err(|_| StatusV1::PluginError)?;
                eng.set_pedal_trajectory(&[pt])
                    .map_err(|_| StatusV1::PluginError)?;
                eng.schedule_strike(&ev)
                    .map_err(|_| StatusV1::PluginError)?;
                EngineVariant::HiHat(Box::new(eng))
            }
        };

        Ok(Self {
            config: cfg,
            context,
            next_frame: 0,
            engine,
            scratch_f64: vec![0.0_f64; MAX_PROCESS_BLOCK_FRAMES as usize],
        })
    }

    pub fn process_block(
        &mut self,
        context: VoiceContextV1,
        start_frame: u64,
        params: &[Param],
        output_q4_28: &mut [i32],
    ) -> Result<(), StatusV1> {
        // Enforce static parameter set & sequential continuity per ABI v1.
        let check_cfg = parse_and_validate_config(params, &context)?;
        if check_cfg != self.config
            || context.sample_rate != self.context.sample_rate
            || context.channel_count != self.context.channel_count
            || context.seed != self.context.seed
            || context.velocity.to_bits() != self.context.velocity.to_bits()
        {
            return Err(StatusV1::InvalidRequest);
        }
        if start_frame != self.next_frame {
            return Err(StatusV1::InvalidRequest);
        }
        let n = output_q4_28.len();
        if n == 0 || n > MAX_PROCESS_BLOCK_FRAMES as usize {
            return Err(StatusV1::InvalidRequest);
        }
        let buf = &mut self.scratch_f64[..n];
        match &mut self.engine {
            EngineVariant::Single(eng) => eng.render_block(buf),
            EngineVariant::HiHat(eng) => eng.render_block(buf),
        }
        let g = self.config.gain;
        for (dst, &src) in output_q4_28.iter_mut().zip(buf.iter()) {
            *dst = quantize_q4_28(src * g)?;
        }
        self.next_frame = self
            .next_frame
            .checked_add(n as u64)
            .ok_or(StatusV1::InvalidRequest)?;
        Ok(())
    }
}

// ============================================================================
// Guest Allocator & Handle Table (strictly bounded FFI boundary)
// ============================================================================

struct RuntimeState {
    next_handle: u32,
    instances: BTreeMap<u32, PluginState>,
    allocations: BTreeMap<u32, (u32, u32)>, // ptr -> (size, align)
}

static RUNTIME: Mutex<RuntimeState> = Mutex::new(RuntimeState {
    next_handle: 1,
    instances: BTreeMap::new(),
    allocations: BTreeMap::new(),
});

/// Required ABI v1 version query export.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn functone_abi_version() -> u32 {
    ABI_VERSION_V1
}

/// Guest heap allocation for Host-owned request/parameter/output buffers.
///
/// # Safety
/// Returns a valid aligned guest pointer or `0` on invalid request / resource limit / OOM.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn functone_alloc(size: u32, align: u32) -> u32 {
    if size == 0
        || (size as usize) > MAX_HOST_ALLOC_BYTES
        || align == 0
        || !align.is_power_of_two()
        || align > 4096
    {
        return 0;
    }
    let Ok(layout) = Layout::from_size_align(size as usize, align as usize) else {
        return 0;
    };
    let Ok(mut rt) = RUNTIME.lock() else {
        return 0;
    };
    if rt.allocations.len() >= MAX_HOST_ALLOCS {
        return 0;
    }
    let ptr = unsafe { alloc(layout) };
    if ptr.is_null() {
        return 0;
    }
    let addr = ptr as usize;
    let Ok(addr32) = u32::try_from(addr) else {
        unsafe { dealloc(ptr, layout) };
        return 0;
    };
    rt.allocations.insert(addr32, (size, align));
    addr32
}

/// Free a guest buffer previously returned by `functone_alloc`.
/// Rejects unknown or mismatched `(ptr, size, align)` descriptors.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn functone_dealloc(ptr: u32, size: u32, align: u32) -> u32 {
    if ptr == 0 || size == 0 || align == 0 || !align.is_power_of_two() {
        return StatusV1::InvalidBuffer as u32;
    }
    let Ok(mut rt) = RUNTIME.lock() else {
        return StatusV1::PluginError as u32;
    };
    match rt.allocations.get(&ptr).copied() {
        Some((s, a)) if s == size && a == align => {
            rt.allocations.remove(&ptr);
            let Ok(layout) = Layout::from_size_align(size as usize, align as usize) else {
                return StatusV1::InvalidBuffer as u32;
            };
            unsafe { dealloc(ptr as usize as *mut u8, layout) };
            StatusV1::Ok as u32
        }
        _ => StatusV1::InvalidBuffer as u32,
    }
}

#[allow(unsafe_code)]
fn read_guest_span(ptr: u32, len: u32) -> Result<Vec<u8>, StatusV1> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr == 0 {
        return Err(StatusV1::InvalidRequest);
    }
    let _ = ptr.checked_add(len).ok_or(StatusV1::InvalidRequest)?;
    let s = unsafe { slice::from_raw_parts(ptr as usize as *const u8, len as usize) };
    Ok(s.to_vec())
}

/// Create a per-Voice Cymbalium instance from a 68-byte ABI v1 Create request.
/// Returns `0` on failure.
///
/// # Safety
/// `ptr` and `len` must reference a valid Host-allocated 68-byte request buffer inside guest memory.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn functone_create(ptr: u32, len: u32) -> u32 {
    if len as usize != CREATE_REQUEST_V1_BYTES || ptr == 0 {
        return 0;
    }
    let Ok(req_bytes) = read_guest_span(ptr, len) else {
        return 0;
    };
    let Ok(req) = decode_create_request(&req_bytes) else {
        return 0;
    };
    let Ok(params) =
        decode_parameters_with(req.parameter_ptr, req.parameter_count, read_guest_span)
    else {
        return 0;
    };
    let Ok(state) = PluginState::create(req.context, &params) else {
        return 0;
    };
    let Ok(mut rt) = RUNTIME.lock() else {
        return 0;
    };
    let handle = rt.next_handle.max(1);
    rt.next_handle = handle.wrapping_add(1).max(1);
    rt.instances.insert(handle, state);
    handle
}

/// Render a contiguous mono Q4.28 block from a 100-byte ABI v1 Process request.
///
/// # Safety
/// `ptr`/`len` must reference a valid 100-byte request and its output span inside guest memory.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn functone_process(ptr: u32, len: u32) -> u32 {
    if len as usize != PROCESS_REQUEST_V1_BYTES || ptr == 0 {
        return StatusV1::InvalidRequest as u32;
    }
    let Ok(req_bytes) = read_guest_span(ptr, len) else {
        return StatusV1::InvalidRequest as u32;
    };
    let req = match decode_process_request(&req_bytes) {
        Ok(r) => r,
        Err(st) => return st as u32,
    };
    if req.input_len_bytes != 0 {
        return StatusV1::InvalidBuffer as u32;
    }
    let expected_bytes = match req.frame_count.checked_mul(4) {
        Some(b) => b,
        None => return StatusV1::InvalidBuffer as u32,
    };
    if req.output_ptr == 0
        || !req.output_ptr.is_multiple_of(4)
        || req.output_len_bytes != expected_bytes
        || req.frame_count == 0
        || req.frame_count > MAX_PROCESS_BLOCK_FRAMES
    {
        return StatusV1::InvalidBuffer as u32;
    }
    let params =
        match decode_parameters_with(req.parameter_ptr, req.parameter_count, read_guest_span) {
            Ok(p) => p,
            Err(st) => return st as u32,
        };

    let mut q_buf = vec![0_i32; req.frame_count as usize];
    let status = {
        let Ok(mut rt) = RUNTIME.lock() else {
            return StatusV1::PluginError as u32;
        };
        let Some(inst) = rt.instances.get_mut(&req.handle) else {
            return StatusV1::InvalidHandle as u32;
        };
        match inst.process_block(req.context, req.start_frame, &params, &mut q_buf) {
            Ok(()) => StatusV1::Ok,
            Err(st) => st,
        }
    };
    if status != StatusV1::Ok {
        return status as u32;
    }

    let out_bytes = unsafe {
        slice::from_raw_parts_mut(
            req.output_ptr as usize as *mut u8,
            req.output_len_bytes as usize,
        )
    };
    for (chunk, &sample) in out_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(q_buf.iter())
    {
        chunk.copy_from_slice(&sample.to_le_bytes());
    }
    StatusV1::Ok as u32
}

/// Destroy an active plugin instance handle.
///
/// # Safety
/// `ptr`/`len` must reference a valid 16-byte ABI v1 Destroy request inside guest memory.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn functone_destroy(ptr: u32, len: u32) -> u32 {
    if len as usize != DESTROY_REQUEST_V1_BYTES || ptr == 0 {
        return StatusV1::InvalidRequest as u32;
    }
    let Ok(req_bytes) = read_guest_span(ptr, len) else {
        return StatusV1::InvalidRequest as u32;
    };
    let req = match decode_destroy_request(&req_bytes) {
        Ok(r) => r,
        Err(st) => return st as u32,
    };
    let Ok(mut rt) = RUNTIME.lock() else {
        return StatusV1::PluginError as u32;
    };
    if rt.instances.remove(&req.handle).is_some() {
        StatusV1::Ok as u32
    } else {
        StatusV1::InvalidHandle as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx(sr: u32, vel: f64) -> VoiceContextV1 {
        VoiceContextV1 {
            sample_rate: sr,
            channel_count: 1,
            voice_start_frame: 0,
            seed: 42,
            frequency_hz: 440.0,
            velocity: vel,
            gate_frames: 12_000,
        }
    }

    #[test]
    fn creates_renders_and_rejects_invalid_params_and_sample_rate() {
        // Invalid sample rate
        assert_eq!(
            parse_and_validate_config(&[], &test_ctx(4000, 0.7)).unwrap_err(),
            StatusV1::Unsupported
        );
        // Invalid strike_position
        let bad_pos = [Param {
            id: "strike_position".into(),
            value: ParamValue::F64(1.5),
        }];
        assert_eq!(
            parse_and_validate_config(&bad_pos, &test_ctx(48_000, 0.7)).unwrap_err(),
            StatusV1::InvalidRequest
        );
        // Unknown preset
        let bad_preset = [Param {
            id: "preset".into(),
            value: ParamValue::String("nonexistent".into()),
        }];
        assert_eq!(
            parse_and_validate_config(&bad_preset, &test_ctx(48_000, 0.7)).unwrap_err(),
            StatusV1::InvalidRequest
        );

        // Valid single-shell render
        let mut st = PluginState::create(test_ctx(48_000, 0.8), &[]).unwrap();
        let mut out = vec![0_i32; 2048];
        st.process_block(test_ctx(48_000, 0.8), 0, &[], &mut out)
            .unwrap();
        assert!(out.iter().any(|&x| x != 0));
    }
}
