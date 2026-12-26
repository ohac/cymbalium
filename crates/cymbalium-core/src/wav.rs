//! Atomic 24-bit PCM Mono WAV writer and audio normalization helpers (zero dependencies).
//!
//! Matches `cymbal_lab.synth.save_wav` and `normalize_audio` (48 kHz / PCM24 / Mono default).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{CymbaliumError, Result};

/// Scale audio to target peak level in dBFS (e.g. `-1.0`). Returns silent copy if peak == 0.
pub fn normalize_audio(samples: &[f64], target_peak_dbfs: f64) -> Vec<f64> {
    let peak = samples.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if peak <= 1e-15 {
        return vec![0.0; samples.len()];
    }
    let target_lin = 10.0_f64.powf(target_peak_dbfs / 20.0);
    let gain = target_lin / peak;
    samples.iter().map(|&x| x * gain).collect()
}

/// Basic peak and RMS audio statistics.
#[derive(Debug, Clone, Copy)]
pub struct AudioStats {
    pub num_samples: usize,
    pub peak: f64,
    pub peak_dbfs: f64,
    pub rms: f64,
    pub rms_dbfs: f64,
    pub all_finite: bool,
    pub clipped: bool,
}

/// Compute peak, RMS, finiteness, and clipping diagnostics.
pub fn compute_audio_stats(samples: &[f64]) -> AudioStats {
    let mut peak = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut all_finite = true;
    for &x in samples {
        if !x.is_finite() {
            all_finite = false;
            continue;
        }
        let a = x.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += x * x;
    }
    let rms = if samples.is_empty() {
        0.0
    } else {
        (sum_sq / (samples.len() as f64)).sqrt()
    };
    let peak_dbfs = if peak > 1e-15 {
        20.0 * peak.log10()
    } else {
        -300.0
    };
    let rms_dbfs = if rms > 1e-15 {
        20.0 * rms.log10()
    } else {
        -300.0
    };
    AudioStats {
        num_samples: samples.len(),
        peak,
        peak_dbfs,
        rms,
        rms_dbfs,
        all_finite,
        clipped: peak > 1.0,
    }
}

/// Atomically write mono 24-bit signed little-endian PCM WAV (`WAVE_FORMAT_PCM`).
///
/// Rejects non-finite samples; clamps to `[-1.0, 1.0]` before 24-bit quantization.
pub fn write_wav_pcm24_mono(path: &Path, samples: &[f64], sample_rate: u32) -> Result<()> {
    for (i, &x) in samples.iter().enumerate() {
        if !x.is_finite() {
            return Err(CymbaliumError::InvalidParameter(format!(
                "non-finite sample at index {i}: {x}"
            )));
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let tmp_path = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|e| e.to_str()).unwrap_or("wav"),
        std::process::id()
    ));

    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 24;
    let bytes_per_sample: u32 = 3;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate * (block_align as u32);
    let data_bytes: u32 = (samples.len() as u64)
        .checked_mul(bytes_per_sample as u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            CymbaliumError::InvalidParameter("WAV file exceeds 4 GiB RIFF limit".into())
        })?;
    let riff_size: u32 = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| CymbaliumError::InvalidParameter("WAV RIFF size overflow".into()))?;

    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::new(file);

        // RIFF header
        w.write_all(b"RIFF")?;
        w.write_all(&riff_size.to_le_bytes())?;
        w.write_all(b"WAVE")?;

        // fmt chunk (16 bytes)
        w.write_all(b"fmt ")?;
        w.write_all(&16u32.to_le_bytes())?;
        w.write_all(&1u16.to_le_bytes())?; // PCM
        w.write_all(&num_channels.to_le_bytes())?;
        w.write_all(&sample_rate.to_le_bytes())?;
        w.write_all(&byte_rate.to_le_bytes())?;
        w.write_all(&block_align.to_le_bytes())?;
        w.write_all(&bits_per_sample.to_le_bytes())?;

        // data chunk
        w.write_all(b"data")?;
        w.write_all(&data_bytes.to_le_bytes())?;

        const MAX_I24: f64 = 8_388_607.0; // 2^23 - 1
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let q = (clamped * MAX_I24).round_ties_even() as i32;
            let q_clamped = q.clamp(-8_388_608, 8_388_607);
            let b = q_clamped.to_le_bytes();
            w.write_all(&b[..3])?;
        }
        w.flush()?;
    }

    fs::rename(&tmp_path, path)?;
    Ok(())
}
