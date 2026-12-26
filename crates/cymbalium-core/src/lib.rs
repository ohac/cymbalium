//! Cymbalium Core — Physical and Stochastic Cymbal Synthesizer DSP Engine.
//!
//! Zero external crate dependencies, `unsafe_code = "forbid"`, `f64` scalar reference:
//! - Versioned mode bank format (`cymbalium-modebank-v1` / `CMYM` binary + JSON manifest)
//! - Exact ZOH stateful second-order modal resonator bank (`LinearModalEngine`)
//! - Bidirectional Hertz + Lankarani–Nikravesh hysteresis stick contact (`hertz`)
//! - Portable deterministic PRNGs (`SplitMix64`, `Xoshiro256PlusPlus`) (`prng`)
//! - Zero-dependency exact bilinear Butterworth SOS & Kellet pink IIR filters (`filter`)
//! - Stochastic Dynamics Mechanisms A–E (`stochastic`) with strict block-size invariance
//! - Unified `CymbalEngine` decoupling Preset, Quality (`Light`/`MinimalHertz`/`Standard`),
//!   Strike Model, and Stochastic configuration (`engine`)
//! - Atomic 24-bit PCM Mono WAV writer (`wav`)

pub mod engine;
pub mod error;
pub mod filter;
pub mod hertz;
pub mod json;
pub mod mode_bank;
pub mod prng;
pub mod resonator;
pub mod sha256;
pub mod stochastic;
pub mod strike;
pub mod wav;

pub use engine::{
    reject_unsupported_feature, CymbalEngine, CymbalEngineConfig, CymbalPreset, QualityTier,
    StrikeModel,
};
pub use error::{CymbaliumError, Result};
pub use hertz::{stick_stiffness_for_hardness, HertzStickParams, StrikeContactDiagnostic};
pub use mode_bank::{ModeBank, ModeBankManifest, ValidationSummary};
pub use prng::{event_uniform_signed, splitmix64_step, SplitMix64, Xoshiro256PlusPlus};
pub use resonator::{EngineConfig, LinearModalEngine};
pub use stochastic::{
    apply_strike_micro_variation, GivensMode, NoiseColor, NoiseDriveMode, StochasticConfig,
    StochasticDiagnostics,
};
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

    fn make_synthetic_bank_raw(freqs: &[f64], sigmas: &[f64]) -> (ModeBankManifest, Vec<u8>) {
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
        (manifest, bin)
    }

    fn make_synthetic_bank(freqs: &[f64], sigmas: &[f64]) -> ModeBank {
        let (manifest, bin) = make_synthetic_bank_raw(freqs, sigmas);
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

        let rms_window = |start_s: f64| -> f64 {
            let s0 = (start_s * 48_000.0) as usize;
            let s1 = s0 + 2400;
            let sq: f64 = audio[s0..s1].iter().map(|&x| x * x).sum();
            (sq / 2400.0).sqrt()
        };
        let db_drop = 20.0 * (rms_window(0.25) / rms_window(1.25)).log10();
        let expected_db = 60.0 / t60_target;
        assert!(
            (db_drop - expected_db).abs() < 0.05,
            "expected {expected_db} dB/s drop, measured {db_drop} dB/s"
        );
    }

    #[test]
    fn rejects_corrupted_cmym_hash_size_and_trailing_bytes() {
        let (manifest, bin) = make_synthetic_bank_raw(&[440.0], &[1.0]);

        // 1. SHA-256 mismatch
        let mut bad_sha = manifest.clone();
        bad_sha.binary_sha256 = "0".repeat(64);
        assert!(ModeBank::from_manifest_and_bytes(bad_sha, &bin)
            .unwrap_err()
            .to_string()
            .contains("SHA-256"));

        // 2. Truncated binary
        assert!(
            ModeBank::from_manifest_and_bytes(manifest.clone(), &bin[..bin.len() - 4])
                .unwrap_err()
                .to_string()
                .contains("length mismatch")
        );

        // 3. Trailing extra bytes with matching SHA & length
        let mut extra = bin.clone();
        extra.extend_from_slice(&[0u8; 8]);
        let mut m_extra = manifest.clone();
        m_extra.binary_byte_length = extra.len();
        m_extra.binary_sha256 = sha256_hex(&extra);
        assert!(ModeBank::from_manifest_and_bytes(m_extra, &extra)
            .unwrap_err()
            .to_string()
            .contains("trailing bytes"));

        // 4. Dimension mismatch (manifest says 2 modes, binary header says 1)
        let mut m_dim = manifest;
        m_dim.mode_count = 2;
        assert!(ModeBank::from_manifest_and_bytes(m_dim, &bin)
            .unwrap_err()
            .to_string()
            .contains("dimensions do not match"));
    }

    #[test]
    fn cy6b_engine_light_off_is_bit_exact_with_cy6a_linear_engine() {
        let bank = make_synthetic_bank(&[310.0, 920.0, 2450.0, 6100.0], &[0.9, 1.4, 2.2, 5.1]);
        let preset = CymbalPreset::from_bank(bank.clone(), HertzStickParams::default());
        let evs = vec![
            StrikeEvent::at_zone("bow", 0.01, 0.72, 0.65, 0.1).unwrap(),
            StrikeEvent::at_zone("edge", 0.08, 0.85, 0.70, 1.3).unwrap(),
        ];

        let mut legacy = LinearModalEngine::new(bank, EngineConfig::new(48_000)).unwrap();
        let a_leg = legacy.render_events_offline(&evs, 0.30).unwrap();

        let mut unified =
            CymbalEngine::new(&preset, CymbalEngineConfig::new(48_000, QualityTier::Light))
                .unwrap();
        let a_uni = unified.render_events_offline(&evs, 0.30).unwrap();
        assert_eq!(a_leg, a_uni);
    }

    #[test]
    fn hertz_contact_is_compression_only_energy_passive_and_block_size_invariant() {
        let bank = make_synthetic_bank(
            &[260.0, 610.0, 1450.0, 3200.0, 5800.0, 9400.0],
            &[0.8, 1.1, 1.8, 2.7, 4.2, 6.5],
        );
        let preset = CymbalPreset::from_bank(bank, HertzStickParams::default());
        let evs = vec![
            StrikeEvent::at_zone("bow", 0.01, 0.80, 0.65, 0.0).unwrap(),
            StrikeEvent::at_zone("bow", 0.05, 0.85, 0.70, 0.4).unwrap(),
        ];

        let mut eng = CymbalEngine::new(
            &preset,
            CymbalEngineConfig::new(48_000, QualityTier::Standard),
        )
        .unwrap();
        let whole = eng.render_events_offline(&evs, 0.25).unwrap();
        let diags = eng.stick_diagnostics();
        assert_eq!(diags.len(), 2);
        for d in diags {
            assert!(
                d.min_force_n >= 0.0,
                "tensile force detected: {}",
                d.min_force_n
            );
            assert!(d.peak_force_n > 1.0, "expected positive peak force");
            assert!(d.total_impulse_ns > 0.0);
            assert!(d.contact_duration_ms > 0.05);
            assert!(d.num_contact_bounces >= 1);
            // Energy passivity: rebound KE + work done on cymbal cannot wildly exceed initial stick KE
            assert!(
                d.stick_ke_rebound_j <= d.stick_ke_initial_j * 1.02 + 1e-6,
                "non-passive rebound KE: {} > {}",
                d.stick_ke_rebound_j,
                d.stick_ke_initial_j
            );
        }
        // Second hit strikes a vibrating cymbal (non-zero surface state at impact!)
        assert!(
            diags[1].cymbal_disp_at_impact_mm.abs() > 1e-6
                || diags[1].cymbal_vel_at_impact_m_s.abs() > 1e-6
        );

        // Block-size invariance across odd/small/large block sizes
        for &blk in &[1usize, 19, 48, 64, 137, 1024] {
            let mut e_blk = CymbalEngine::new(
                &preset,
                CymbalEngineConfig::new(48_000, QualityTier::Standard),
            )
            .unwrap();
            e_blk.schedule_strikes(&evs).unwrap();
            let mut chunked = vec![0.0_f64; whole.len()];
            let mut pos = 0;
            while pos < chunked.len() {
                let end = (pos + blk).min(chunked.len());
                e_blk.render_block(&mut chunked[pos..end]);
                pos = end;
            }
            assert_eq!(whole, chunked, "Hertz block size {blk} diverged");
        }
    }

    #[test]
    fn stochastic_all_mechanisms_block_invariant_silent_at_rest_and_chokes_cleanly() {
        let bank = make_synthetic_bank(
            &[260.0, 610.0, 1450.0, 3200.0, 5800.0, 9400.0],
            &[0.8, 1.1, 1.8, 2.7, 4.2, 6.5],
        );
        let preset = CymbalPreset::from_bank(bank, HertzStickParams::default());
        let evs = vec![
            StrikeEvent::at_zone("bow", 0.01, 0.80, 0.65, 0.2).unwrap(),
            StrikeEvent::at_zone("edge", 0.09, 0.88, 0.72, 1.1).unwrap(),
        ];

        // 1. Zero input => exact 0.0 silence even with Strong stochastic enabled!
        let mut cfg_zero = CymbalEngineConfig::new(48_000, QualityTier::Standard);
        cfg_zero.stochastic = StochasticConfig::strong();
        let mut eng_zero = CymbalEngine::new(&preset, cfg_zero).unwrap();
        let silent = eng_zero.render_events_offline(&[], 0.3).unwrap();
        assert!(
            silent.iter().all(|&x| x == 0.0),
            "stochastic engine must emit exact 0.0 with zero strikes"
        );

        // 2. Block-size invariance & reset reproducibility with ALL A-E active
        let mut cfg = CymbalEngineConfig::new(48_000, QualityTier::Standard);
        cfg.stochastic = StochasticConfig::medium();
        let mut eng = CymbalEngine::new(&preset, cfg.clone()).unwrap();
        let whole = eng.render_events_offline(&evs, 0.35).unwrap();
        assert!(compute_audio_stats(&whole).all_finite);

        // Reset + re-render must be bit-for-bit identical
        let again = eng.render_events_offline(&evs, 0.35).unwrap();
        assert_eq!(
            whole, again,
            "reset did not restore exact stochastic reproducibility"
        );

        for &blk in &[1usize, 37, 48, 64, 128, 513] {
            let mut e_blk = CymbalEngine::new(&preset, cfg.clone()).unwrap();
            e_blk.schedule_strikes(&evs).unwrap();
            let mut chunked = vec![0.0_f64; whole.len()];
            let mut pos = 0;
            while pos < chunked.len() {
                let end = (pos + blk).min(chunked.len());
                e_blk.render_block(&mut chunked[pos..end]);
                pos = end;
            }
            assert_eq!(whole, chunked, "Stochastic block size {blk} diverged");
        }

        // 3. Choke silences modal + noise + shimmer cleanly
        let mut cfg_choke = CymbalEngineConfig::new(48_000, QualityTier::Standard);
        cfg_choke.stochastic = StochasticConfig::strong();
        cfg_choke.choke_time_s = Some(0.15);
        let mut eng_choke = CymbalEngine::new(&preset, cfg_choke).unwrap();
        let choked = eng_choke.render_events_offline(&evs, 0.65).unwrap();
        let tail_rms = compute_audio_stats(&choked[24_000..]).rms; // t = 0.50..0.65 s (350 ms after choke)
        assert!(
            tail_rms < 1e-6,
            "choke did not silence stochastic output cleanly: tail_rms={tail_rms}"
        );
    }

    #[test]
    fn givens_energy_canonical_conserves_physical_energy_under_strong_damping() {
        // Deliberately strongly damped low-Q modes (Q ~ 5) where |z|^2 != 2*E_k
        let bank =
            make_synthetic_bank(&[200.0, 210.0, 420.0, 435.0], &[120.0, 125.0, 240.0, 250.0]);
        let preset = CymbalPreset::from_bank(bank, HertzStickParams::default());
        let ev = StrikeEvent::at_zone("bow", 0.002, 0.9, 0.7, 0.2).unwrap();

        let mut cfg_std = CymbalEngineConfig::new(48_000, QualityTier::Light);
        cfg_std.stochastic = StochasticConfig::givens_only();
        cfg_std.stochastic.givens_mode = GivensMode::StandardComplexState;
        let mut e_std = CymbalEngine::new(&preset, cfg_std).unwrap();
        let _ = e_std
            .render_events_offline(std::slice::from_ref(&ev), 0.08)
            .unwrap();
        let d_std = e_std.stochastic_diagnostics();
        assert!(d_std.max_givens_rel_norm_err < 1e-13);

        let mut cfg_can = CymbalEngineConfig::new(48_000, QualityTier::Light);
        cfg_can.stochastic = StochasticConfig::givens_only();
        cfg_can.stochastic.givens_mode = GivensMode::EnergyCanonical;
        let mut e_can = CymbalEngine::new(&preset, cfg_can).unwrap();
        let _ = e_can.render_events_offline(&[ev], 0.08).unwrap();
        let d_can = e_can.stochastic_diagnostics();
        assert!(
            d_can.max_givens_rel_energy_err < 1e-13,
            "EnergyCanonical must conserve physical energy to machine precision, got {}",
            d_can.max_givens_rel_energy_err
        );
    }

    #[test]
    fn explicitly_rejects_unimplemented_cy6c_features() {
        assert!(matches!(
            QualityTier::parse("full"),
            Err(CymbaliumError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            StrikeModel::parse("brush"),
            Err(CymbaliumError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            StrikeModel::parse("mallet"),
            Err(CymbaliumError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            StrikeModel::parse("external"),
            Err(CymbaliumError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            reject_unsupported_feature("sizzle"),
            Err(CymbaliumError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            reject_unsupported_feature("hihat"),
            Err(CymbaliumError::UnsupportedFeature(_))
        ));
    }
}
