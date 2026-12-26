//! Generic External Audio Excitation Interface (Sidechain / Modal Resonator Effect).
//!
//! Pure sample-buffer API inside `cymbalium-core` (ZERO file I/O):
//! - Unidirectional generalized modal force `F_k^ext(t) = sum_j gain_j * scale * phi_k(r_j, theta_j) * x_j(t)`
//! - Supports arbitrary sample-rate conversion (`resample_sinc_mono`), causal 2nd-order 20 Hz
//!   Butterworth DC removal, and optional 3rd-order Butterworth bandpass filtering
//! - Shares the exact modal vibration state with built-in Stick / Mallet / Brush strikes,
//!   Sizzle, Stochastic DSP, and Full Nonlinear SAV
//! - Defaults to wet-only resonator output (`dry_mix = 0.0`); optional dry pass-through supported
//! - WAV file loading lives strictly in `cymbalium-cli`

use std::f64::consts::PI;

use crate::error::{CymbaliumError, Result};
use crate::filter::{butter_bandpass_sos, butter_highpass_sos, resample_sinc_mono};
use crate::json::JsonValue;
use crate::prng::Xoshiro256PlusPlus;

/// Configuration for one spatial external audio excitation channel driving `(r, theta)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalChannelConfig {
    pub sample_rate: u32,
    pub radius_norm: f64,
    pub angle_rad: f64,
    pub gain: f64,
    pub start_time_s: f64,
    pub dc_remove: bool,
    pub bandpass_hz: Option<[f64; 2]>,
    pub external_force_scale: f64,
}

impl Default for ExternalChannelConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            radius_norm: 0.62,
            angle_rad: 0.0,
            gain: 1.0,
            start_time_s: 0.0,
            dc_remove: true,
            bandpass_hz: None,
            external_force_scale: 120.0,
        }
    }
}

impl ExternalChannelConfig {
    pub fn validate(&self) -> Result<()> {
        if !(8_000..=384_000).contains(&self.sample_rate) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "external channel sample_rate {} outside 8000..=384000",
                self.sample_rate
            )));
        }
        if !self.radius_norm.is_finite() || !(0.0..=1.0).contains(&self.radius_norm) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "external radius_norm must be in [0, 1], got {}",
                self.radius_norm
            )));
        }
        if !self.angle_rad.is_finite() {
            return Err(CymbaliumError::InvalidParameter(
                "external angle_rad must be finite".into(),
            ));
        }
        if !self.gain.is_finite() || !(0.0..=100.0).contains(&self.gain) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "external gain must be in [0, 100], got {}",
                self.gain
            )));
        }
        if !self.start_time_s.is_finite() || self.start_time_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "external start_time_s must be finite and >= 0".into(),
            ));
        }
        if !self.external_force_scale.is_finite() || self.external_force_scale <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(
                "external_force_scale must be finite and > 0".into(),
            ));
        }
        if let Some([lo, hi]) = self.bandpass_hz {
            if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi <= lo {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "external bandpass_hz [{lo}, {hi}] is invalid"
                )));
            }
        }
        Ok(())
    }

    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        let mut c = Self::default();
        if let Some(v) = obj.opt_u64("sample_rate")? {
            c.sample_rate = v as u32;
        }
        if let Some(v) = obj.opt_f64("radius_norm")? {
            c.radius_norm = v;
        }
        if let Some(v) = obj.opt_f64("angle_rad")? {
            c.angle_rad = v;
        }
        if let Some(v) = obj.opt_f64("gain")? {
            c.gain = v;
        }
        if let Some(v) = obj.opt_f64("start_time_s")?.or(obj.opt_f64("time_s")?) {
            c.start_time_s = v;
        }
        if let Some(v) = obj.opt_bool("dc_remove")? {
            c.dc_remove = v;
        }
        if let Some(v) = obj.opt_f64("external_force_scale")? {
            c.external_force_scale = v;
        }
        if let Some(arr_v) = obj.get("bandpass_hz") {
            let arr = arr_v.as_array().ok_or_else(|| {
                CymbaliumError::Json("bandpass_hz must be a 2-element number array".into())
            })?;
            if arr.len() != 2 {
                return Err(CymbaliumError::Json(
                    "bandpass_hz must have exactly 2 elements [low_hz, high_hz]".into(),
                ));
            }
            let lo = arr[0]
                .as_f64()
                .ok_or_else(|| CymbaliumError::Json("bandpass_hz[0] must be finite".into()))?;
            let hi = arr[1]
                .as_f64()
                .ok_or_else(|| CymbaliumError::Json("bandpass_hz[1] must be finite".into()))?;
            c.bandpass_hz = Some([lo, hi]);
        }
        c.validate()?;
        Ok(c)
    }
}

/// Preprocess a raw mono `f64` excitation buffer onto `target_sr`:
/// validates finiteness, resamples if needed, applies optional causal 20 Hz Butterworth DC
/// high-pass & 3rd-order Butterworth bandpass, and scales by `cfg.gain`.
pub fn preprocess_external_samples(
    samples: &[f64],
    cfg: &ExternalChannelConfig,
    target_sr: u32,
) -> Result<Vec<f64>> {
    cfg.validate()?;
    if !(8_000..=384_000).contains(&target_sr) {
        return Err(CymbaliumError::InvalidParameter(format!(
            "target_sr {target_sr} outside 8000..=384000"
        )));
    }
    if samples.is_empty() || cfg.gain == 0.0 {
        return Ok(Vec::new());
    }
    for (i, &x) in samples.iter().enumerate() {
        if !x.is_finite() {
            return Err(CymbaliumError::InvalidParameter(format!(
                "non-finite sample in external audio input at index {i}"
            )));
        }
    }

    let mut x = if cfg.sample_rate != target_sr {
        resample_sinc_mono(samples, cfg.sample_rate, target_sr)?
    } else {
        samples.to_vec()
    };

    let sr_f = target_sr as f64;
    let nyq = 0.5 * sr_f;

    if cfg.dc_remove && x.len() >= 32 {
        let mut hp = butter_highpass_sos(2, 20.0, sr_f)?;
        for s in &mut x {
            *s = hp.process(*s);
        }
    }

    if let Some([lo, hi]) = cfg.bandpass_hz {
        if x.len() >= 32 {
            let f_lo = lo.max(20.0);
            let f_hi = hi.min(nyq * 0.94);
            if f_lo < f_hi {
                let mut bp = butter_bandpass_sos(3, f_lo, f_hi, sr_f)?;
                for s in &mut x {
                    *s = bp.process(*s);
                }
            }
        }
    }

    let g = cfg.gain;
    for s in &mut x {
        *s *= g;
    }
    Ok(x)
}

// ===========================================================================
// Deterministic Built-In Test / Resonator Effect Signal Generators
// ===========================================================================

/// Crisp 0.25 ms raised-cosine impulse excitation.
pub fn make_impulse_excitation(sample_rate: u32, duration_s: f64) -> Vec<f64> {
    let sr = sample_rate as f64;
    let n = (duration_s * sr).round_ties_even().max(1.0) as usize;
    let mut x = vec![0.0_f64; n];
    let w_len = ((0.00025 * sr).round_ties_even() as usize).max(4);
    let s0 = (0.01 * sr).round_ties_even() as usize;
    for i in 0..w_len {
        if s0 + i < n {
            let t = PI * (i as f64) / ((w_len - 1).max(1) as f64);
            x[s0 + i] = t.sin().powi(2);
        }
    }
    x
}

/// Logarithmic sine sweep revealing the cymbal modal transfer function (Resonator Effect).
pub fn make_sine_sweep_excitation(
    sample_rate: u32,
    duration_s: f64,
    f_start_hz: f64,
    f_end_hz: f64,
) -> Vec<f64> {
    let sr = sample_rate as f64;
    let n = (duration_s * sr).round_ties_even().max(1.0) as usize;
    let k = (f_end_hz / f_start_hz).ln() / duration_s.max(1e-6);
    let mut x = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / sr;
        let phase = 2.0 * PI * f_start_hz * ((k * t).exp() - 1.0) / k;
        let env = (t / 0.03).min(1.0) * ((duration_s - t) / 0.05).clamp(0.0, 1.0);
        x.push(0.12 * env * phase.sin());
    }
    x
}

/// Deterministic band-limited noise burst (3rd-order Butterworth bandpass, unit-RMS normalized).
pub fn make_bandlimited_noise_burst(
    sample_rate: u32,
    duration_s: f64,
    f_lo_hz: f64,
    f_hi_hz: f64,
    seed: u64,
) -> Result<Vec<f64>> {
    let sr = sample_rate as f64;
    let n = (duration_s * sr).round_ties_even().max(1.0) as usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut sos = butter_bandpass_sos(3, f_lo_hz, f_hi_hz.min(0.47 * sr), sr)?;
    let scale = 1.0 / sos.white_noise_rms_gain(4096);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / sr;
        let u = (t / duration_s.max(1e-6)).clamp(0.0, 1.0);
        let env = (PI * u).sin().max(0.0).powf(1.5);
        let y = sos.process(rng.next_normal_f64()) * scale;
        out.push(0.10 * env * y);
    }
    Ok(out)
}

/// Short synthetic percussive transient (pitched body thump + crisp band-limited snap).
pub fn make_short_percussive_signal(
    sample_rate: u32,
    duration_s: f64,
    seed: u64,
) -> Result<Vec<f64>> {
    let sr = sample_rate as f64;
    let n = (duration_s * sr).round_ties_even().max(1.0) as usize;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut sos = butter_bandpass_sos(2, 1500.0, 8500.0_f64.min(0.47 * sr), sr)?;
    let mut snap = Vec::with_capacity(n);
    let mut max_snap = 1e-9_f64;
    for i in 0..n {
        let t = (i as f64) / sr;
        let s = sos.process(rng.next_normal_f64()) * (-55.0 * t).exp();
        if s.abs() > max_snap {
            max_snap = s.abs();
        }
        snap.push(s);
    }
    let mut out = Vec::with_capacity(n);
    for (i, &sn) in snap.iter().enumerate() {
        let t = (i as f64) / sr;
        let body = (-28.0 * t).exp() * (2.0 * PI * (210.0 + 180.0 * (-90.0 * t).exp()) * t).sin();
        out.push(0.28 * (0.35 * body + 0.55 * (sn / max_snap)));
    }
    Ok(out)
}

/// Sustained harmonic chord excitation (Resonator Effect: CY5.5 E05, exact Python match).
pub fn make_sustained_chord_signal(sample_rate: u32, duration_s: f64) -> Vec<f64> {
    let sr = sample_rate as f64;
    let n = (duration_s * sr).round_ties_even().max(1.0) as usize;
    let base_freqs = [220.0_f64, 329.63, 493.88];
    let mut sig = vec![0.0_f64; n];
    let mut max_abs = 1e-9_f64;
    for (i, slot) in sig.iter_mut().enumerate() {
        let t = (i as f64) / sr;
        let mut acc = 0.0_f64;
        for &f0 in &base_freqs {
            for h in 1..=6usize {
                let hf = h as f64;
                acc += (1.0 / hf.powf(1.2)) * (2.0 * PI * f0 * hf * t + 0.3 * hf).sin();
            }
        }
        *slot = acc;
        if acc.abs() > max_abs {
            max_abs = acc.abs();
        }
    }
    let mut out = Vec::with_capacity(n);
    for (i, &s) in sig.iter().enumerate() {
        let t = (i as f64) / sr;
        let env = (t / 0.18).min(1.0) * ((duration_s - t) / 0.25).clamp(0.0, 1.0);
        out.push(0.08 * env * (s / max_abs));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_removes_dc_and_resamples_cleanly() {
        let raw = vec![0.5_f64; 2400];
        let cfg = ExternalChannelConfig {
            sample_rate: 44_100,
            dc_remove: true,
            ..Default::default()
        };
        let proc_s = preprocess_external_samples(&raw, &cfg, 48_000).unwrap();
        assert!(proc_s.len() > 2500);
        // After transient settles, DC component is strongly attenuated
        let tail_mean: f64 = proc_s[proc_s.len() - 400..].iter().sum::<f64>() / 400.0;
        assert!(tail_mean.abs() < 0.05, "DC not removed: {tail_mean}");
    }

    #[test]
    fn preprocess_rejects_non_finite_samples() {
        let cfg = ExternalChannelConfig::default();
        assert!(preprocess_external_samples(&[0.0, f64::NAN, 0.0], &cfg, 48_000).is_err());
    }
}
