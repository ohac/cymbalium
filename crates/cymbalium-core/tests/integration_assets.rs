//! Integration tests validating all exported CMYM v1 mode banks and presets on disk.

use std::path::PathBuf;

use cymbalium_core::{
    compute_audio_stats, parse_events_json, EngineConfig, LinearModalEngine, ModeBank,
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
        ("cy1_plate_32", 32usize, 0usize),
        ("cy1_plate_128", 128, 0),
        ("cy3_classic_ride", 512, 6),
        ("cy4_natural_ride", 512, 6),
        ("cy5_bright_ride", 512, 6),
        ("cy5_crash_18_medium", 512, 6),
    ];

    let ev_text = std::fs::read_to_string(root.join("examples/multi_zone_hits.json"))
        .expect("example events file");
    let seq = parse_events_json(&ev_text).expect("valid events json");

    for (preset_id, expected_modes, min_blocks) in presets {
        let path = root.join("presets").join(format!("{preset_id}.json"));
        let bank = ModeBank::load_from_path(&path)
            .unwrap_or_else(|e| panic!("failed to load {preset_id}: {e}"));
        let summary = bank.validate().expect("mode bank valid");
        assert_eq!(summary.mode_count, expected_modes, "{preset_id} mode count");
        assert!(
            summary.mixing_block_count >= min_blocks,
            "{preset_id} mixing blocks"
        );
        assert!(summary.binary_sha256_verified);

        let mut engine = LinearModalEngine::new(bank, EngineConfig::new(48_000)).unwrap();
        let audio = engine.render_events_offline(&seq.events[..2], 1.2).unwrap();
        let stats = compute_audio_stats(&audio);
        assert!(stats.all_finite, "{preset_id} produced non-finite output");
        assert!(!stats.clipped, "{preset_id} clipped unexpectedly");
        assert!(stats.peak > 1e-4, "{preset_id} unexpectedly silent");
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
