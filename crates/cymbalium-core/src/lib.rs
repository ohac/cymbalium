//! Cymbalium Core — Physical and Stochastic Cymbal Synthesizer DSP Engine.
//!
//! CY6a establishes the zero-dependency, zero-`unsafe` `f64` scalar reference implementation:
//! - Versioned mode bank format (`cymbalium-modebank-v1` / `CMYM` binary + JSON manifest)
//! - Exact ZOH stateful second-order modal resonator bank (block-size invariant)
//! - Unidirectional Hertz-inspired strike excitation & spatial `(r, theta)` evaluation
//! - Atomic 24-bit PCM Mono WAV writer

pub mod error;
pub mod json;
pub mod mode_bank;
pub mod resonator;
pub mod sha256;
pub mod strike;
pub mod wav;

pub use error::{CymbaliumError, Result};
pub use mode_bank::{ModeBank, ModeBankManifest, ValidationSummary};
pub use resonator::{EngineConfig, LinearModalEngine};
pub use strike::{
    compute_contact_duration_s, generate_strike_force, parse_events_json, EventSequenceFile,
    StrikeEvent,
};
pub use wav::{compute_audio_stats, normalize_audio, write_wav_pcm24_mono, AudioStats};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mode_bank::{
        GeometryMaterialMeta, ModeBankManifest, NormalizationContract, ProvenanceInfo,
        BINARY_MAGIC, BINARY_VERSION, FORMAT_VERSION_STR, LN_1000,
    };
    use crate::sha256::sha256_hex;

    fn make_synthetic_bank(freqs: &[f64], sigmas: &[f64]) -> ModeBank {
        let m = freqs.len();
        let g = 5usize;
        let radial_grid = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let mut radial_profiles = Vec::with_capacity(m * g);
        for k in 0..m {
            for &r in &radial_grid {
                radial_profiles.push((1.0 + 0.1 * (k as f64)) * (0.2 + 0.8 * r * r));
            }
        }
        let excitation_gains = vec![1.0; m];
        let initial_phases = vec![0.0; m];
        let radiation_weights = vec![0.5; m];
        let nodal_diameters: Vec<u32> = (0..m).map(|k| (k % 4) as u32).collect();
        let nodal_circles = vec![0u32; m];
        let angular_parity: Vec<i8> = (0..m)
            .map(|k| match k % 4 {
                0 => 0,
                1 => 1,
                2 => -1,
                _ => 1,
            })
            .collect();

        // Serialize to valid CMYM v1 binary to test full round-trip parser too!
        let mut bin = Vec::new();
        bin.extend_from_slice(BINARY_MAGIC);
        bin.extend_from_slice(&BINARY_VERSION.to_le_bytes());
        bin.extend_from_slice(&0u32.to_le_bytes());
        bin.extend_from_slice(&(m as u32).to_le_bytes());
        bin.extend_from_slice(&(g as u32).to_le_bytes());
        bin.extend_from_slice(&0u32.to_le_bytes());
        for arr in [
            freqs,
            sigmas,
            &excitation_gains,
            &initial_phases,
            &radiation_weights,
        ] {
            for &v in arr {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &v in &nodal_diameters {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &nodal_circles {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &angular_parity {
            bin.push(v as u8);
        }
        for &v in &radial_grid {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &radial_profiles {
            bin.extend_from_slice(&v.to_le_bytes());
        }

        let manifest = ModeBankManifest {
            format_version: FORMAT_VERSION_STR.into(),
            instrument_id: "test_synthetic".into(),
            display_name: "Synthetic Test Plate".into(),
            family: "test".into(),
            description: "Unit test mode bank".into(),
            generator_version: "test".into(),
            source_artifact_hash: "test".into(),
            sample_rate_origin_hz: 48_000,
            mode_count: m,
            radial_grid_len: g,
            mixing_block_count: 0,
            binary_file: "test.cmym.bin".into(),
            binary_endianness: "little".into(),
            binary_float_type: "f64".into(),
            binary_byte_length: bin.len(),
            binary_sha256: sha256_hex(&bin),
            provenance: ProvenanceInfo {
                origin_phase: "test".into(),
                physical_model: "synthetic".into(),
                calibration_basis: "none".into(),
                license_status: "MIT".into(),
                redistribution_note: "test".into(),
            },
            geometry_material: GeometryMaterialMeta {
                profile_type: "flat_plate".into(),
                diameter_m: 0.508,
                thickness_summary: "1.2 mm".into(),
                density_kg_m3: 8600.0,
                youngs_modulus_pa: 1.05e11,
                poissons_ratio: 0.33,
                shell_mass_kg: 2.0,
            },
            normalization: NormalizationContract {
                modal_mass: "unit_modal_mass".into(),
                output_gain: 1.0,
                reference_impulse_scale: 0.1,
                default_contact_time_ms: 0.18,
                bell_radius_norm: 0.20,
                bow_radius_norm: 0.62,
                edge_radius_norm: 0.94,
                stick_hardness_scale: 1.0,
                bell_hardness_scale: 1.0,
                bell_level_trim_db: 0.0,
            },
        };

        ModeBank::from_manifest_and_bytes(manifest, &bin).expect("valid synthetic bank")
    }

    #[test]
    fn zero_input_produces_exact_silence_and_reset_restores_rest() {
        let bank = make_synthetic_bank(&[440.0, 1230.0, 3810.0], &[1.2, 2.5, 4.0]);
        let mut eng = LinearModalEngine::new(bank, EngineConfig::new(48_000)).unwrap();
        let mut out = vec![1.0; 1024];
        eng.render_block(&mut out);
        assert!(out.iter().all(|&x| x == 0.0));

        let ev = StrikeEvent::at_zone("bow", 0.01, 0.8, 0.65, 0.0).unwrap();
        let audio = eng.render_events_offline(&[ev], 0.25).unwrap();
        assert!(compute_audio_stats(&audio).peak > 1e-4);

        eng.reset();
        assert_eq!(eng.total_mechanical_energy(), 0.0);
        let mut silent = vec![9.0; 512];
        eng.render_block(&mut silent);
        assert!(silent.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn block_size_invariance_is_bit_exact() {
        let bank = make_synthetic_bank(&[310.0, 920.0, 2450.0, 6100.0], &[0.9, 1.4, 2.2, 5.1]);
        let evs = vec![
            StrikeEvent::at_zone("bow", 0.01, 0.72, 0.65, 0.1).unwrap(),
            StrikeEvent::at_zone("edge", 0.045, 0.85, 0.70, 1.3).unwrap(),
            StrikeEvent::at_zone("bell", 0.09, 0.60, 0.80, 2.1).unwrap(),
        ];

        let mut eng_whole =
            LinearModalEngine::new(bank.clone(), EngineConfig::new(48_000)).unwrap();
        let whole = eng_whole.render_events_offline(&evs, 0.30).unwrap();

        for &blk in &[1usize, 37, 64, 128, 513, 4096] {
            let mut eng = LinearModalEngine::new(bank.clone(), EngineConfig::new(48_000)).unwrap();
            eng.schedule_strikes(&evs).unwrap();
            let mut chunked = vec![0.0_f64; whole.len()];
            let mut pos = 0;
            while pos < chunked.len() {
                let end = (pos + blk).min(chunked.len());
                eng.render_block(&mut chunked[pos..end]);
                pos = end;
            }
            assert_eq!(
                whole, chunked,
                "block size {blk} diverged from whole render"
            );
        }
    }

    #[test]
    fn nyquist_guard_mutes_modes_on_lower_sample_rate() {
        let bank = make_synthetic_bank(&[500.0, 4000.0, 15000.0, 20000.0], &[1.0, 1.5, 3.0, 4.0]);
        let eng = LinearModalEngine::new(bank, EngineConfig::new(22_050)).unwrap();
        assert_eq!(eng.active_mode_count(), 2);
        assert_eq!(eng.muted_above_nyquist(), 2);
    }

    #[test]
    fn single_mode_matches_analytic_t60_and_decays_cleanly() {
        let t60_target = 1.5_f64;
        let sigma = LN_1000 / t60_target;
        let bank = make_synthetic_bank(&[1000.0], &[sigma]);
        let mut eng = LinearModalEngine::new(bank, EngineConfig::new(48_000)).unwrap();
        let ev = StrikeEvent::new(0.0, 0.7, 0.0, 0.8, 0.65, None).unwrap();
        let audio = eng.render_events_offline(&[ev], 2.0).unwrap();

        // Measure RMS over 50 ms windows at t=0.25s and t=1.25s (delta_t = 1.0s => -40.0 dB)
        let rms_window = |start_s: f64| -> f64 {
            let s0 = (start_s * 48_000.0) as usize;
            let s1 = s0 + 2400;
            let sq: f64 = audio[s0..s1].iter().map(|&x| x * x).sum();
            (sq / 2400.0).sqrt()
        };
        let db_drop = 20.0 * (rms_window(0.25) / rms_window(1.25)).log10();
        let expected_db = 60.0 / t60_target; // 40.0 dB in 1.0 s
        assert!(
            (db_drop - expected_db).abs() < 0.05,
            "expected {expected_db} dB/s drop, measured {db_drop} dB/s"
        );
    }

    #[test]
    fn rejects_corrupted_sha256_binary() {
        let bank = make_synthetic_bank(&[440.0], &[1.0]);
        let mut bad_manifest = bank.manifest.clone();
        bad_manifest.binary_sha256 = "0".repeat(64);
        let dummy = vec![0u8; bad_manifest.binary_byte_length];
        let err = ModeBank::from_manifest_and_bytes(bad_manifest, &dummy).unwrap_err();
        assert!(err.to_string().contains("SHA-256"));
    }
}
