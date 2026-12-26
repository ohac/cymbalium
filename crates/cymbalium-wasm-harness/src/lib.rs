//! Minimal zero-dependency `wasm32-unknown-unknown` C-ABI harness for `cymbalium-core`.
//!
//! Safety scope: `unsafe` is strictly confined to this FFI boundary crate for:
//! 1. Host linear-memory allocation (`wasm_alloc` / `wasm_free`).
//! 2. Constructing temporary slices from caller-supplied `(ptr, len)` pairs.
//! 3. Opaque handle ownership (`Box::into_raw` / `Box::from_raw`).
//!
//! `cymbalium-core` and `cymbalium-cli` remain `unsafe_code = "forbid"`.

use std::slice;
use std::str;

use cymbalium_core::{
    ComputeBackend, CymbalEngine, CymbalEngineConfig, CymbalPreset, QualityTier, StochasticConfig,
    StrikeEvent,
};

fn decode_quality(code: u32) -> Option<QualityTier> {
    match code {
        0 => Some(QualityTier::Light),
        1 => Some(QualityTier::MinimalHertz),
        2 => Some(QualityTier::Standard),
        3 => Some(QualityTier::Full),
        _ => None,
    }
}

fn decode_backend(code: u32) -> Option<ComputeBackend> {
    match code {
        0 => Some(ComputeBackend::F64Reference),
        1 => Some(ComputeBackend::F64Optimized),
        2 => Some(ComputeBackend::F32),
        _ => None,
    }
}

fn decode_stochastic(code: u32) -> Option<StochasticConfig> {
    match code {
        0 => Some(StochasticConfig::off()),
        1 => Some(StochasticConfig::mild()),
        2 => Some(StochasticConfig::medium()),
        3 => Some(StochasticConfig::strong()),
        4 => Some(StochasticConfig::independent_ou_only()),
        5 => Some(StochasticConfig::givens_only()),
        _ => None,
    }
}

/// Allocate `len` bytes in WASM linear memory for host-to-guest uploads.
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Free `len` bytes previously allocated with `wasm_alloc`.
///
/// # Safety
/// `ptr` must have been returned by `wasm_alloc(len)` and not already freed.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let _ = unsafe { Vec::from_raw_parts(ptr, 0, len) };
    }
}

#[allow(unsafe_code)]
unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Construct an opaque `CymbalEngine` purely from in-memory Preset/CMYM/(optional CMYN) buffers.
///
/// Returns null on invalid input or validation failure.
///
/// # Safety
/// All non-null pointers must remain valid for the duration of this call.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn cym_create(
    preset_json_ptr: *const u8,
    preset_json_len: usize,
    active_manifest_ptr: *const u8,
    active_manifest_len: usize,
    active_bin_ptr: *const u8,
    active_bin_len: usize,
    nl_manifest_ptr: *const u8,
    nl_manifest_len: usize,
    nl_bin_ptr: *const u8,
    nl_bin_len: usize,
    sample_rate: u32,
    quality_code: u32,
    backend_code: u32,
    stoch_code: u32,
) -> *mut CymbalEngine {
    let preset_json = if preset_json_len > 0 {
        let Some(bytes) = (unsafe { slice_from_raw(preset_json_ptr, preset_json_len) }) else {
            return std::ptr::null_mut();
        };
        match str::from_utf8(bytes) {
            Ok(s) => Some(s),
            Err(_) => return std::ptr::null_mut(),
        }
    } else {
        None
    };

    let Some(act_m_bytes) = (unsafe { slice_from_raw(active_manifest_ptr, active_manifest_len) })
    else {
        return std::ptr::null_mut();
    };
    let Ok(act_m) = str::from_utf8(act_m_bytes) else {
        return std::ptr::null_mut();
    };
    let Some(act_bin) = (unsafe { slice_from_raw(active_bin_ptr, active_bin_len) }) else {
        return std::ptr::null_mut();
    };

    let nl_pair = if nl_manifest_len > 0 && nl_bin_len > 0 {
        let Some(nm_b) = (unsafe { slice_from_raw(nl_manifest_ptr, nl_manifest_len) }) else {
            return std::ptr::null_mut();
        };
        let Ok(nm) = str::from_utf8(nm_b) else {
            return std::ptr::null_mut();
        };
        let Some(nb) = (unsafe { slice_from_raw(nl_bin_ptr, nl_bin_len) }) else {
            return std::ptr::null_mut();
        };
        Some((nm, nb))
    } else {
        None
    };

    let (Some(quality), Some(backend), Some(stoch)) = (
        decode_quality(quality_code),
        decode_backend(backend_code),
        decode_stochastic(stoch_code),
    ) else {
        return std::ptr::null_mut();
    };

    let Ok(preset) = CymbalPreset::from_memory(preset_json, (act_m, act_bin), None, nl_pair) else {
        return std::ptr::null_mut();
    };
    let mut cfg = CymbalEngineConfig::new(sample_rate, quality);
    cfg.backend = backend;
    cfg.stochastic = stoch;

    match CymbalEngine::new(&preset, cfg) {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Destroy a `CymbalEngine` previously returned by `cym_create`.
///
/// # Safety
/// `ptr` must be null or a live pointer returned by `cym_create`.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn cym_destroy(ptr: *mut CymbalEngine) {
    if !ptr.is_null() {
        let _ = unsafe { Box::from_raw(ptr) };
    }
}

/// Schedule a strike at `sample_offset` relative to the engine's current sample clock.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `ptr` must be a live pointer returned by `cym_create`.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn cym_schedule_strike(
    ptr: *mut CymbalEngine,
    sample_offset: usize,
    radius_norm: f64,
    angle_rad: f64,
    velocity: f64,
    stick_hardness: f64,
) -> i32 {
    if ptr.is_null() {
        return -1;
    }
    let eng = unsafe { &mut *ptr };
    let Ok(ev) = StrikeEvent::new(0.0, radius_norm, angle_rad, velocity, stick_hardness, None)
    else {
        return -1;
    };
    match eng.schedule_strike_at_offset(sample_offset, &ev) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Render `len` mono `f32` samples into `out_ptr`. Returns `0` on success, `-1` on error.
///
/// # Safety
/// `ptr` must be a live handle and `out_ptr` must point to writable memory for `len` `f32` values.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn cym_render_f32(
    ptr: *mut CymbalEngine,
    out_ptr: *mut f32,
    len: usize,
) -> i32 {
    if ptr.is_null() || (len > 0 && out_ptr.is_null()) {
        return -1;
    }
    let eng = unsafe { &mut *ptr };
    let out = if len == 0 {
        &mut []
    } else {
        unsafe { slice::from_raw_parts_mut(out_ptr, len) }
    };
    eng.render_block_f32(out);
    0
}

/// Reset engine state to exact rest.
///
/// # Safety
/// `ptr` must be null or a live handle.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn cym_reset(ptr: *mut CymbalEngine) {
    if !ptr.is_null() {
        unsafe { &mut *ptr }.reset();
    }
}

/// Query causal latency [samples].
///
/// # Safety
/// `ptr` must be null or a live handle.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn cym_latency_samples(ptr: *const CymbalEngine) -> usize {
    if ptr.is_null() {
        return 0;
    }
    unsafe { &*ptr }.latency_samples()
}

/// Query runtime DSP state footprint [bytes].
///
/// # Safety
/// `ptr` must be null or a live handle.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn cym_dsp_state_bytes(ptr: *const CymbalEngine) -> usize {
    if ptr.is_null() {
        return 0;
    }
    unsafe { &*ptr }.dsp_state_bytes()
}

/// Query active mode count.
///
/// # Safety
/// `ptr` must be null or a live handle.
#[allow(unsafe_code)]
#[no_mangle]
pub unsafe extern "C" fn cym_active_mode_count(ptr: *const CymbalEngine) -> usize {
    if ptr.is_null() {
        return 0;
    }
    unsafe { &*ptr }.active_mode_count()
}
