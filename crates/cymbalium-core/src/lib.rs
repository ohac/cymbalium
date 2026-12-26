//! Cymbalium Core — Physical and Stochastic Cymbal Synthesizer DSP Engine.
//!
//! Zero external crate dependencies, `unsafe_code = "forbid"`, `f64` scalar reference:
//! - Versioned mode bank (`cymbalium-modebank-v1` / `CMYM`) & nonlinear SAV coupling
//!   (`cymbalium-nonlinear-v1` / `CMYN`) formats
//! - Exact ZOH stateful second-order modal resonator bank (`LinearModalEngine`)
//! - Bidirectional Hertz + Lankarani–Nikravesh hysteresis stick contact (`hertz`)
//! - Portable deterministic PRNGs (`SplitMix64`, `Xoshiro256PlusPlus`) (`prng`)
//! - Zero-dependency Butterworth SOS, Kellet pink IIR, Kaiser FIR decimator & sinc resampler (`filter`)
//! - Stochastic Dynamics Mechanisms A–E + Independent OU + Givens (`stochastic`)
//! - Dual-Shell Hi-Hat with Improved CY5.5 Pedal Chick, Open Shimmer & Brush support (`hihat`)
//! - Unified Mallet (Hertz / SmoothPulse) & Wire-Brush (Tap/Slap/Sweep/Scrape/Swirl) exciters (`exciters`)
//! - Passive Rivet / Chain Sizzle add-on (`sizzle`)
//! - Pure sample-buffer External Audio Excitation (`external`)
//! - Full Nonlinear SAV Modal Integrator with damped prewarping (`nonlinear_sav`)
//! - Unified `CymbalEngine` decoupling Preset, Quality (`Light`/`MinimalHertz`/`Standard`/`Full`),
//!   Exciter, Stochastic DSP, and Sizzle (`engine`)

pub mod engine;
pub mod error;
pub mod exciters;
pub mod external;
pub mod filter;
pub mod hertz;
pub mod hihat;
pub mod json;
pub mod kernels;
pub mod mode_bank;
pub mod nonlinear_sav;
pub mod prng;
pub mod resonator;
pub mod sha256;
pub mod sizzle;
pub mod stochastic;
pub mod strike;
pub mod wav;

pub use engine::{
    reject_unsupported_feature, CymbalEngine, CymbalEngineConfig, CymbalPreset, QualityTier,
    StrikeModel,
};
pub use error::{CymbaliumError, Result};
pub use exciters::{
    build_brush_micro_impacts, eval_brush_gesture_state, generate_mallet_roll_events,
    generate_mallet_smooth_pulse, mallet_patch_spatial_response, BrushDiagnostics, BrushGesture,
    BrushGestureKind, BrushParams, MalletMode, MalletParams,
};
pub use external::{
    make_bandlimited_noise_burst, make_impulse_excitation, make_short_percussive_signal,
    make_sine_sweep_excitation, make_sustained_chord_signal, preprocess_external_samples,
    ExternalChannelConfig,
};
pub use hertz::{stick_stiffness_for_hardness, HertzStickParams, StrikeContactDiagnostic};
pub use hihat::{
    HiHatConfig, HiHatDiagnostics, HiHatEngine, HiHatPairParams, HiHatPreset, PedalControlPoint,
};
pub use kernels::ComputeBackend;
pub use mode_bank::{ModeBank, ModeBankManifest, ValidationSummary};
pub use nonlinear_sav::{
    NonlinearCouplingBank, NonlinearCouplingManifest, SavDiagnostics, SavNonlinearState,
};
pub use prng::{event_uniform_signed, splitmix64_step, SplitMix64, Xoshiro256PlusPlus};
pub use resonator::{EngineConfig, LinearModalEngine};
pub use sizzle::{SizzleConfig, SizzleDiagnostics, SizzleMode, SizzleType};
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
            assert_eq!(whole, chunked, "block size {blk} diverged");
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
        assert!((db_drop - expected_db).abs() < 0.05);
    }

    #[test]
    fn rejects_corrupted_cmym_hash_size_and_trailing_bytes() {
        let (manifest, bin) = make_synthetic_bank_raw(&[440.0], &[1.0]);

        let mut bad_sha = manifest.clone();
        bad_sha.binary_sha256 = "0".repeat(64);
        assert!(ModeBank::from_manifest_and_bytes(bad_sha, &bin)
            .unwrap_err()
            .to_string()
            .contains("SHA-256"));

        assert!(
            ModeBank::from_manifest_and_bytes(manifest.clone(), &bin[..bin.len() - 4])
                .unwrap_err()
                .to_string()
                .contains("length mismatch")
        );

        let mut extra = bin.clone();
        extra.extend_from_slice(&[0u8; 8]);
        let mut m_extra = manifest.clone();
        m_extra.binary_byte_length = extra.len();
        m_extra.binary_sha256 = sha256_hex(&extra);
        assert!(ModeBank::from_manifest_and_bytes(m_extra, &extra)
            .unwrap_err()
            .to_string()
            .contains("trailing bytes"));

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
            assert!(d.min_force_n >= 0.0);
            assert!(d.peak_force_n > 1.0);
            assert!(d.total_impulse_ns > 0.0);
            assert!(d.stick_ke_rebound_j <= d.stick_ke_initial_j * 1.02 + 1e-6);
        }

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
    fn stochastic_sizzle_brush_and_external_invariants() {
        let bank = make_synthetic_bank(
            &[260.0, 610.0, 1450.0, 3200.0, 5800.0, 9400.0],
            &[0.8, 1.1, 1.8, 2.7, 4.2, 6.5],
        );
        let preset = CymbalPreset::from_bank(bank, HertzStickParams::default());
        let evs = vec![
            StrikeEvent::at_zone("bow", 0.01, 0.80, 0.65, 0.2).unwrap(),
            StrikeEvent::at_zone("edge", 0.09, 0.88, 0.72, 1.1).unwrap(),
        ];

        // 1. Sizzle OFF == bit-exact with no-sizzle Standard
        let mut e_base = CymbalEngine::new(
            &preset,
            CymbalEngineConfig::new(48_000, QualityTier::Standard),
        )
        .unwrap();
        let a_base = e_base.render_events_offline(&evs, 0.25).unwrap();

        let mut cfg_sz_off = CymbalEngineConfig::new(48_000, QualityTier::Standard);
        cfg_sz_off.sizzle = SizzleConfig::off();
        let mut e_sz_off = CymbalEngine::new(&preset, cfg_sz_off).unwrap();
        assert_eq!(a_base, e_sz_off.render_events_offline(&evs, 0.25).unwrap());

        // 2. Sizzle ON + zero input => exact 0.0 silence
        let mut cfg_sz_zero = CymbalEngineConfig::new(48_000, QualityTier::Standard);
        cfg_sz_zero.sizzle = SizzleConfig::rivet_medium(5580);
        let mut e_sz_zero = CymbalEngine::new(&preset, cfg_sz_zero.clone()).unwrap();
        let sil = e_sz_zero.render_events_offline(&[], 0.30).unwrap();
        assert!(sil.iter().all(|&x| x == 0.0));

        // 3. Sizzle ON + Stochastic ON => block-size invariant & reset reproducible
        cfg_sz_zero.stochastic = StochasticConfig::medium();
        let mut e_combo = CymbalEngine::new(&preset, cfg_sz_zero.clone()).unwrap();
        let whole = e_combo.render_events_offline(&evs, 0.35).unwrap();
        assert!(compute_audio_stats(&whole).all_finite);
        let again = e_combo.render_events_offline(&evs, 0.35).unwrap();
        assert_eq!(whole, again);

        for &blk in &[1usize, 37, 48, 128] {
            let mut e_b = CymbalEngine::new(&preset, cfg_sz_zero.clone()).unwrap();
            e_b.schedule_strikes(&evs).unwrap();
            let mut chunked = vec![0.0_f64; whole.len()];
            let mut pos = 0;
            while pos < chunked.len() {
                let end = (pos + blk).min(chunked.len());
                e_b.render_block(&mut chunked[pos..end]);
                pos = end;
            }
            assert_eq!(whole, chunked, "Sizzle+Stoch block size {blk} diverged");
        }

        // 4. Choke silences Stochastic + Sizzle cleanly
        let mut cfg_choke = cfg_sz_zero;
        cfg_choke.choke_time_s = Some(0.15);
        let mut e_choke = CymbalEngine::new(&preset, cfg_choke).unwrap();
        let ch = e_choke.render_events_offline(&evs, 0.65).unwrap();
        assert!(compute_audio_stats(&ch[24_000..]).rms < 1e-6);

        // 5. External audio buffer excitation (zero input -> silence; impulse -> rings & decays)
        let mut e_ext =
            CymbalEngine::new(&preset, CymbalEngineConfig::new(48_000, QualityTier::Light))
                .unwrap();
        let imp = make_impulse_excitation(48_000, 0.05);
        e_ext
            .schedule_external_channel(&ExternalChannelConfig::default(), &imp)
            .unwrap();
        let mut ext_out = vec![0.0_f64; 24_000];
        e_ext.render_block(&mut ext_out);
        assert!(compute_audio_stats(&ext_out).peak > 1e-4);
    }

    #[test]
    fn givens_energy_canonical_conserves_physical_energy_under_strong_damping() {
        let bank =
            make_synthetic_bank(&[200.0, 210.0, 420.0, 435.0], &[120.0, 125.0, 240.0, 250.0]);
        let preset = CymbalPreset::from_bank(bank, HertzStickParams::default());
        let ev = StrikeEvent::at_zone("bow", 0.002, 0.9, 0.7, 0.2).unwrap();

        let mut cfg_can = CymbalEngineConfig::new(48_000, QualityTier::Light);
        cfg_can.stochastic = StochasticConfig::givens_only();
        cfg_can.stochastic.givens_mode = GivensMode::EnergyCanonical;
        let mut e_can = CymbalEngine::new(&preset, cfg_can).unwrap();
        let _ = e_can
            .render_events_offline(std::slice::from_ref(&ev), 0.08)
            .unwrap();
        assert!(e_can.stochastic_diagnostics().max_givens_rel_energy_err < 1e-13);
    }

    #[test]
    fn full_quality_without_nonlinear_manifest_is_explicitly_rejected() {
        let bank = make_synthetic_bank(&[440.0], &[1.0]);
        let preset = CymbalPreset::from_bank(bank, HertzStickParams::default());
        let err = CymbalEngine::new(&preset, CymbalEngineConfig::new(48_000, QualityTier::Full))
            .unwrap_err();
        assert!(err.to_string().contains("nonlinear_manifest"));
    }

    #[test]
    fn cy6d_backends_block_size_invariant_and_accurate() {
        let bank = make_synthetic_bank(
            &[
                120.0, 310.0, 920.0, 2450.0, 6100.0, 9800.0, 14200.0, 17500.0,
            ],
            &[0.5, 0.9, 1.4, 2.2, 5.1, 7.5, 11.0, 15.0],
        );
        let preset = CymbalPreset::from_bank(bank.clone(), HertzStickParams::default());
        let evs = vec![
            StrikeEvent::at_zone("bow", 0.01, 0.72, 0.65, 0.1).unwrap(),
            StrikeEvent::at_zone("edge", 0.08, 0.85, 0.70, 1.3).unwrap(),
        ];

        // 1. LinearModalEngine F64Ref vs F64Opt vs F32
        let mut e_ref = LinearModalEngine::new(bank.clone(), EngineConfig::new(48_000)).unwrap();
        let a_ref = e_ref.render_events_offline(&evs, 0.40).unwrap();

        for &backend in &[ComputeBackend::F64Optimized, ComputeBackend::F32] {
            let mut e_w = LinearModalEngine::new(
                bank.clone(),
                EngineConfig::new(48_000).with_backend(backend),
            )
            .unwrap();
            let whole = e_w.render_events_offline(&evs, 0.40).unwrap();
            assert!(compute_audio_stats(&whole).all_finite);

            let max_err = a_ref
                .iter()
                .zip(&whole)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if backend == ComputeBackend::F64Optimized {
                assert!(max_err < 1e-12, "Linear f64-opt max_err={max_err}");
            } else {
                assert!(max_err < 5e-4, "Linear f32 max_err={max_err}");
            }

            for &blk in &[1usize, 37, 64, 128, 513] {
                let mut e_b = LinearModalEngine::new(
                    bank.clone(),
                    EngineConfig::new(48_000).with_backend(backend),
                )
                .unwrap();
                e_b.schedule_strikes(&evs).unwrap();
                let mut chunked = vec![0.0_f64; whole.len()];
                let mut pos = 0;
                while pos < chunked.len() {
                    let end = (pos + blk).min(chunked.len());
                    e_b.render_block(&mut chunked[pos..end]);
                    pos = end;
                }
                assert_eq!(
                    whole, chunked,
                    "Linear {backend:?} block size {blk} diverged"
                );
            }
        }

        // 2. DeterministicHertz & Unified (with stochastic) block-size invariance
        for &stoch_on in &[false, true] {
            for &backend in &[ComputeBackend::F64Optimized, ComputeBackend::F32] {
                let mut cfg = CymbalEngineConfig::new(48_000, QualityTier::Standard);
                cfg.backend = backend;
                if stoch_on {
                    cfg.stochastic = StochasticConfig::medium();
                }
                let mut e_w = CymbalEngine::new(&preset, cfg.clone()).unwrap();
                let whole = e_w.render_events_offline(&evs, 0.30).unwrap();
                assert!(compute_audio_stats(&whole).all_finite);

                for &blk in &[1usize, 19, 48, 64, 137] {
                    let mut e_b = CymbalEngine::new(&preset, cfg.clone()).unwrap();
                    e_b.schedule_strikes(&evs).unwrap();
                    let mut chunked = vec![0.0_f64; whole.len()];
                    let mut pos = 0;
                    while pos < chunked.len() {
                        let end = (pos + blk).min(chunked.len());
                        e_b.render_block(&mut chunked[pos..end]);
                        pos = end;
                    }
                    assert_eq!(
                        whole, chunked,
                        "CymbalEngine stoch={stoch_on} {backend:?} blk={blk} diverged"
                    );
                }
            }
        }
    }

    #[test]
    fn cy6d_f32_low_freq_long_t60_high_q_and_silence_choke() {
        // Low freq (95 Hz), long T60 (6.0 s), high-Q mode
        let t60_target = 6.0_f64;
        let sigma = LN_1000 / t60_target;
        let bank = make_synthetic_bank(
            &[95.0, 240.0, 1000.0, 4000.0],
            &[sigma, sigma, sigma, sigma * 1.5],
        );
        let mut e_ref = LinearModalEngine::new(bank.clone(), EngineConfig::new(48_000)).unwrap();
        let mut e_f32 = LinearModalEngine::new(
            bank.clone(),
            EngineConfig::new(48_000).with_backend(ComputeBackend::F32),
        )
        .unwrap();

        // Zero input -> exact 0.0
        let mut sil = vec![1.0_f32; 512];
        e_f32.render_block_f32(&mut sil);
        assert!(sil.iter().all(|&x| x == 0.0));
        e_f32.reset();

        // Weak + strong strike and 10 s decay (no NaN/Inf, matches T60)
        let ev = StrikeEvent::new(0.0, 0.7, 0.0, 0.85, 0.65, None).unwrap();
        let a_ref = e_ref
            .render_events_offline(std::slice::from_ref(&ev), 10.0)
            .unwrap();
        let a_f32 = e_f32
            .render_events_offline(std::slice::from_ref(&ev), 10.0)
            .unwrap();
        assert!(compute_audio_stats(&a_f32).all_finite);

        let rms_win = |buf: &[f64], t_s: f64| -> f64 {
            let s0 = (t_s * 48_000.0) as usize;
            let len = 4800;
            (buf[s0..s0 + len].iter().map(|&x| x * x).sum::<f64>() / (len as f64)).sqrt()
        };
        let drop_ref = 20.0 * (rms_win(&a_ref, 0.5) / rms_win(&a_ref, 3.5)).log10();
        let drop_f32 = 20.0 * (rms_win(&a_f32, 0.5) / rms_win(&a_f32, 3.5)).log10();
        assert!(
            (drop_ref - drop_f32).abs() < 0.25,
            "f32 T60 drift too large: ref={drop_ref:.3} dB vs f32={drop_f32:.3} dB"
        );

        // Choke via trigger_choke_at_offset on Light with enable_runtime_choke = true
        let preset = CymbalPreset::from_bank(bank, HertzStickParams::default());
        let mut cfg = CymbalEngineConfig::new(48_000, QualityTier::Light);
        cfg.backend = ComputeBackend::F32;
        cfg.enable_runtime_choke = true;
        let mut eng = CymbalEngine::new(&preset, cfg).unwrap();
        assert_eq!(eng.latency_samples(), 0);
        assert!(eng.estimated_tail_s() > 5.0);
        assert!(eng.dsp_state_bytes() > 0);
        eng.schedule_strike_at_offset(0, &ev).unwrap();
        let mut head = vec![0.0_f32; 4800];
        eng.render_block_f32(&mut head);
        assert!(head.iter().any(|&x| x.abs() > 1e-4));
        eng.trigger_choke_at_offset(0).unwrap();
        let mut tail = vec![0.0_f32; 24_000];
        eng.render_block_f32(&mut tail);
        let tail_rms = (tail[19_200..]
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / 4800.0)
            .sqrt();
        assert!(
            tail_rms < 1e-6,
            "choke failed to silence f32 engine: rms={tail_rms}"
        );
    }

    #[test]
    fn cy6d_preset_from_memory_matches_metadata() {
        let (manifest, bin) = make_synthetic_bank_raw(&[440.0, 880.0], &[1.0, 2.0]);
        let manifest_json = format!(
            r#"{{
  "format_version": "{}",
  "instrument_id": "{}",
  "display_name": "{}",
  "family": "{}",
  "description": "{}",
  "generator_version": "{}",
  "source_artifact_hash": "{}",
  "sample_rate_origin_hz": {},
  "mode_count": {},
  "radial_grid_len": {},
  "mixing_block_count": 0,
  "binary_file": "{}",
  "binary_endianness": "little",
  "binary_float_type": "f64",
  "binary_byte_length": {},
  "binary_sha256": "{}",
  "provenance": {{
    "origin_phase": "test",
    "physical_model": "synthetic",
    "calibration_basis": "none",
    "license_status": "MIT",
    "redistribution_note": "test"
  }},
  "geometry_material": {{
    "profile_type": "flat_plate",
    "diameter_m": 0.508,
    "thickness_summary": "1.2 mm",
    "density_kg_m3": 8600.0,
    "youngs_modulus_pa": 1.05e11,
    "poissons_ratio": 0.33,
    "shell_mass_kg": 2.0
  }},
  "normalization": {{
    "modal_mass": "unit_modal_mass",
    "output_gain": 1.0,
    "reference_impulse_scale": 0.1,
    "default_contact_time_ms": 0.18,
    "bell_radius_norm": 0.20,
    "bow_radius_norm": 0.62,
    "edge_radius_norm": 0.94,
    "stick_hardness_scale": 1.0,
    "bell_hardness_scale": 1.0,
    "bell_level_trim_db": 0.0
  }}
}}"#,
            manifest.format_version,
            manifest.instrument_id,
            manifest.display_name,
            manifest.family,
            manifest.description,
            manifest.generator_version,
            manifest.source_artifact_hash,
            manifest.sample_rate_origin_hz,
            manifest.mode_count,
            manifest.radial_grid_len,
            manifest.binary_file,
            manifest.binary_byte_length,
            manifest.binary_sha256,
        );
        let preset = CymbalPreset::from_memory(None, (&manifest_json, &bin), None, None).unwrap();
        assert_eq!(preset.preset_id, "test_synthetic");
        assert!(preset.mode_banks_memory_bytes() > 0);
        assert_eq!(
            ComputeBackend::parse("f64-ref").unwrap(),
            ComputeBackend::F64Reference
        );
        assert_eq!(
            ComputeBackend::parse("f64").unwrap(),
            ComputeBackend::F64Optimized
        );
        assert_eq!(ComputeBackend::parse("f32").unwrap(), ComputeBackend::F32);
        assert!(ComputeBackend::parse("invalid").is_err());
    }
}
