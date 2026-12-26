//! Zero-dependency RIFF/WAVE reader strictly scoped to `cymbalium-cli` (keeps `cymbalium-core`
//! free of audio file I/O for pure sample-buffer host/WASM integration).
//!
//! Supports PCM16, PCM24, PCM32, and IEEE Float32 (mono or multi-channel downmixed to mono `f64`),
//! with strict 128 MiB file size safety cap.

use std::fs;
use std::path::Path;

const MAX_WAV_INPUT_BYTES: usize = 128 * 1024 * 1024;

/// Read a WAV file into mono `f64` samples in `[-1, 1]` plus its sample rate [Hz].
pub fn read_wav_mono_f64(path: &Path) -> Result<(Vec<f64>, u32), String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read WAV '{}': {e}", path.display()))?;
    if bytes.len() > MAX_WAV_INPUT_BYTES {
        return Err(format!(
            "WAV file '{}' size {} exceeds safety cap {MAX_WAV_INPUT_BYTES}",
            path.display(),
            bytes.len()
        ));
    }
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!(
            "'{}' is not a valid RIFF/WAVE file",
            path.display()
        ));
    }

    let mut pos = 12usize;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut fmt_found = false;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err("truncated WAV chunk".into());
        }
        let chunk = &bytes[pos..pos + size];
        if id == b"fmt " {
            if chunk.len() < 16 {
                return Err("truncated WAV fmt chunk".into());
            }
            audio_fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            fmt_found = true;
        } else if id == b"data" {
            data_slice = Some(chunk);
        }
        // RIFF chunks are padded to even byte boundaries
        pos += size + (size & 1);
    }

    if !fmt_found {
        return Err("missing WAV 'fmt ' chunk".into());
    }
    let data = data_slice.ok_or_else(|| "missing WAV 'data' chunk".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("invalid WAV channels or sample_rate".into());
    }
    let ch = channels as usize;
    let bps = (bits_per_sample as usize) / 8;
    if bps == 0 || !matches!(audio_fmt, 1 | 3) {
        return Err(format!(
            "unsupported WAV format tag {audio_fmt} / {bits_per_sample}-bit (expected PCM 16/24/32 or IEEE float32)"
        ));
    }
    let frame_bytes = ch * bps;
    let n_frames = data.len() / frame_bytes;
    let inv_ch = 1.0 / (ch as f64);
    let mut out = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let f_off = f * frame_bytes;
        let mut acc = 0.0_f64;
        for c in 0..ch {
            let off = f_off + c * bps;
            let sample = match (audio_fmt, bits_per_sample) {
                (1, 16) => {
                    let v = i16::from_le_bytes([data[off], data[off + 1]]);
                    (v as f64) / 32768.0
                }
                (1, 24) => {
                    let sign = if (data[off + 2] & 0x80) != 0 {
                        0xFFu8
                    } else {
                        0x00u8
                    };
                    let v = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], sign]);
                    (v as f64) / 8_388_608.0
                }
                (1, 32) => {
                    let v = i32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    (v as f64) / 2_147_483_648.0
                }
                (3, 32) => {
                    let v = f32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    v as f64
                }
                _ => {
                    return Err(format!(
                        "unsupported WAV encoding fmt={audio_fmt}, bits={bits_per_sample}"
                    ));
                }
            };
            if !sample.is_finite() {
                return Err("non-finite sample in WAV data".into());
            }
            acc += sample;
        }
        out.push(acc * inv_ch);
    }

    Ok((out, sample_rate))
}
