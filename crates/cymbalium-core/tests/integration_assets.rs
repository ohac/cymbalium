//! Integration tests validating all exported CMYM v1 mode banks, presets, quality tiers,
//! bidirectional Hertz contact, and stochastic dynamics on disk.

use std::path::PathBuf;

use cymbalium_core::{
    compute_audio_stats, parse_events_json, CymbalEngine, CymbalEngineConfig, CymbalPreset,
    EngineConfig, LinearModalEngine, ModeBank, QualityTier, StochasticConfig, StrikeEvent,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn all_exported_presets_validate_and_render_cleanly() {
    let root = workspace_root();
    let presets = [
        ("cy1_plate_32", 32usize, 0usize, false),
        ("cy1_plate_128", 128, 0, false),
        ("cy3_classic_ride", 512, 6, true),
        ("cy4_natural_ride", 512, 6, true),
        ("cy4_dark_jazz_ride", 512, 6, true),
        ("cy4_defined_ride", 512, 6, true),
        ("cy5_bright_ride", 512, 6, true),
        ("cy5_crash_16_thin", 512, 6, true),
        ("cy5_crash_18_medium", 512, 6, true),
    ];

    let ev_text = std::fs::read_to_string(root.join("examples/multi_zone_hits.json"))
        .expect("example events file");
    let seq = parse_events_json(&ev_text).expect("valid events json");

    for (preset_id, expected_modes, min_blocks, has_base) in presets {
        let path = root.join("presets").join(format!("{preset_id}.json"));
        let preset = CymbalPreset::load_from_path(&path)
            .unwrap_or_else(|e| panic!("failed to load {preset_id}: {e}"));
        let summary = preset.active_bank.validate().expect("mode bank valid");
        assert_eq!(summary.mode_count, expected_modes, "{preset_id} mode count");
        assert!(
            summary.mixing_block_count >= min_blocks,
            "{preset_id} mixing blocks"
        );
        assert!(summary.binary_sha256_verified);
        assert_eq!(
            preset.base_bank.is_some(),
            has_base,
            "{preset_id} base_bank presence"
        );
        if let Some(bb) = &preset.base_bank {
            let bsum = bb.validate().expect("base bank valid");
            assert_eq!(bsum.mode_count, expected_modes);
            assert_eq!(bsum.mixing_block_count, 0);
            assert!(bsum.binary_sha256_verified);
        }

        // Light (CY6a path)
        let mut engine =
            LinearModalEngine::new(preset.active_bank.clone(), EngineConfig::new(48_000)).unwrap();
        let audio = engine.render_events_offline(&seq.events[..2], 0.8).unwrap();
        let stats = compute_audio_stats(&audio);
        assert!(stats.all_finite, "{preset_id} light non-finite");
        assert!(!stats.clipped, "{preset_id} light clipped");
        assert!(stats.peak > 1e-4, "{preset_id} light silent");

        // Standard (Bidirectional Hertz) on all shell presets (render 1.25 s to cover both t=0.03 s and t=1.05 s)
        if has_base {
            let mut std_eng = CymbalEngine::new(
                &preset,
                CymbalEngineConfig::new(48_000, QualityTier::Standard),
            )
            .unwrap();
            let std_audio = std_eng
                .render_events_offline(&seq.events[..2], 1.25)
                .unwrap();
            let s_stats = compute_audio_stats(&std_audio);
            assert!(s_stats.all_finite, "{preset_id} standard non-finite");
            assert!(s_stats.peak > 1e-4, "{preset_id} standard silent");
            assert_eq!(std_eng.stick_diagnostics().len(), 2);
            for d in std_eng.stick_diagnostics() {
                assert!(d.min_force_n >= 0.0);
                assert!(d.total_impulse_ns > 0.0);
            }
        }
    }
}

#[test]
fn exported_hammered_shell_is_block_size_invariant_and_deterministic() {
    let root = workspace_root();
    let path = root.join("presets/cy4_natural_ride.json");
    let bank = ModeBank::load_from_path(&path).expect("cy4_natural_ride");
    let ev_text = std::fs::read_to_string(root.join("examples/jazz_swing_ride.json")).unwrap();
    let seq = parse_events_json(&ev_text).unwrap();

    let mut e1 = LinearModalEngine::new(bank.clone(), EngineConfig::new(48_000)).unwrap();
    let full = e1.render_events_offline(&seq.events, 1.0).unwrap();

    let mut e2 = LinearModalEngine::new(bank, EngineConfig::new(48_000)).unwrap();
    e2.schedule_strikes(&seq.events).unwrap();
    let mut chunked = vec![0.0_f64; full.len()];
    let mut pos = 0;
    while pos < chunked.len() {
        let end = (pos + 73).min(chunked.len());
        e2.render_block(&mut chunked[pos..end]);
        pos = end;
    }
    assert_eq!(full, chunked);
}

#[test]
fn cy6b_standard_minimal_hertz_and_stochastic_presets_are_block_invariant() {
    let root = workspace_root();
    let preset = CymbalPreset::load_from_path(&root.join("presets/cy4_natural_ride.json")).unwrap();
    let ev_text = std::fs::read_to_string(root.join("examples/lingering_restrikes.json")).unwrap();
    let seq = parse_events_json(&ev_text).unwrap();

    let configs: Vec<(QualityTier, StochasticConfig)> = vec![
        (QualityTier::MinimalHertz, StochasticConfig::off()),
        (QualityTier::Standard, StochasticConfig::off()),
        (QualityTier::Standard, StochasticConfig::medium()),
        (
            QualityTier::Standard,
            StochasticConfig::independent_ou_only(),
        ),
        (QualityTier::Standard, StochasticConfig::givens_only()),
    ];

    for (quality, stoch) in configs {
        let mut cfg = CymbalEngineConfig::new(48_000, quality);
        cfg.stochastic = stoch;
        cfg.adapt_zones = true;

        let mut e_whole = CymbalEngine::new(&preset, cfg.clone()).unwrap();
        let whole = e_whole
            .render_events_offline(&seq.events[..3], 1.2)
            .unwrap();
        let stats = compute_audio_stats(&whole);
        assert!(stats.all_finite);
        assert!(stats.peak > 1e-4);

        let mut e_chunk = CymbalEngine::new(&preset, cfg).unwrap();
        e_chunk.schedule_strikes(&seq.events[..3]).unwrap();
        let mut chunked = vec![0.0_f64; whole.len()];
        let mut pos = 0;
        while pos < chunked.len() {
            let end = (pos + 113).min(chunked.len());
            e_chunk.render_block(&mut chunked[pos..end]);
            pos = end;
        }
        assert_eq!(
            whole, chunked,
            "block-size invariance failed for quality={:?}",
            quality
        );
    }
}

#[test]
fn stochastic_example_config_file_parses_and_renders_crash_cleanly() {
    let root = workspace_root();
    let preset =
        CymbalPreset::load_from_path(&root.join("presets/cy5_crash_16_thin.json")).unwrap();
    let stoch_text = std::fs::read_to_string(root.join("examples/stochastic_medium.json")).unwrap();
    let stoch_json = cymbalium_core::json::parse_json(&stoch_text).unwrap();
    let stoch = StochasticConfig::from_json(&stoch_json).unwrap();

    let mut cfg = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    cfg.stochastic = stoch;
    cfg.adapt_zones = true;

    let mut eng = CymbalEngine::new(&preset, cfg).unwrap();
    let ev = StrikeEvent::at_zone("edge", 0.02, 0.95, 0.70, 0.0).unwrap();
    let audio = eng.render_events_offline(&[ev], 1.5).unwrap();
    let stats = compute_audio_stats(&audio);
    assert!(stats.all_finite);
    assert!(stats.peak > 1e-3);
}
