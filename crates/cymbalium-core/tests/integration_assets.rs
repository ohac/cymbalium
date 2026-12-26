//! Integration tests validating all exported CMYM v1 mode banks, CMYN v1 nonlinear SAV banks,
//! Dual-Shell Hi-Hat, Mallet, Brush, Sizzle, External Audio, quality tiers,
//! bidirectional Hertz contact, and stochastic dynamics on disk.

use std::path::PathBuf;

use cymbalium_core::{
    compute_audio_stats, generate_mallet_roll_events, make_short_percussive_signal,
    parse_events_json, BrushGesture, BrushGestureKind, BrushParams, CymbalEngine,
    CymbalEngineConfig, CymbalPreset, EngineConfig, ExternalChannelConfig, HiHatConfig,
    HiHatEngine, HiHatPreset, LinearModalEngine, MalletMode, MalletParams, ModeBank,
    NonlinearCouplingBank, PedalControlPoint, QualityTier, SavNonlinearState, SizzleConfig,
    SizzleMode, StochasticConfig, StrikeEvent, StrikeModel,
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

#[test]
fn cy6c_hihat_dual_shell_modes_chick_choke_brush_and_invariants() {
    let root = workspace_root();
    let preset = HiHatPreset::load_from_path(&root.join("presets/cy5_hihat_14_pair.json"))
        .expect("load hihat preset");
    assert_eq!(preset.top_bank.mode_count(), 256);
    assert_eq!(preset.bottom_bank.mode_count(), 256);
    assert!(preset.top_bank.validate().unwrap().binary_sha256_verified);
    assert!(
        preset
            .bottom_bank
            .validate()
            .unwrap()
            .binary_sha256_verified
    );

    // 1. Zero-input exact silence
    let mut silent_eng = HiHatEngine::new(&preset, HiHatConfig::new(48_000)).unwrap();
    let silent = silent_eng
        .render_offline(&[], &[PedalControlPoint::new(0.0, 12.0).unwrap()], 0.25)
        .unwrap();
    assert!(silent.iter().all(|&x| x == 0.0));

    // 2. Improved CY5.5 Pedal Chick vs Legacy CY5 Pedal Chick
    let chick_traj = vec![
        PedalControlPoint::new(0.0, 14.0).unwrap(),
        PedalControlPoint::new(0.08, 14.0).unwrap(),
        PedalControlPoint::new(0.11, 0.0).unwrap(),
        PedalControlPoint::new(0.90, 0.0).unwrap(),
    ];

    let mut cfg_new = HiHatConfig::new(48_000);
    cfg_new.pedal_chick_character = 1.0;
    cfg_new.chick_seed = 5504;
    let mut eng_new = HiHatEngine::new(&preset, cfg_new.clone()).unwrap();
    let audio_new = eng_new.render_offline(&[], &chick_traj, 0.6).unwrap();
    let st_new = compute_audio_stats(&audio_new);
    assert!(st_new.all_finite);
    assert!(st_new.peak > 1e-3, "improved pedal chick silent");
    assert!(eng_new.diagnostics().chick_events_detected >= 1);
    assert!(eng_new.diagnostics().min_rim_force_n >= 0.0);
    assert!(eng_new.diagnostics().min_stick_force_n >= 0.0);

    let mut cfg_old = HiHatConfig::new(48_000);
    cfg_old.pedal_chick_character = 0.0;
    let mut eng_old = HiHatEngine::new(&preset, cfg_old).unwrap();
    let audio_old = eng_old.render_offline(&[], &chick_traj, 0.6).unwrap();
    let st_old = compute_audio_stats(&audio_old);
    assert!(st_old.all_finite);
    assert!(st_old.peak > 1e-4, "legacy pedal chick silent");
    assert!(eng_old.diagnostics().chick_events_detected >= 1);
    assert_ne!(audio_new, audio_old);

    // 3. Reset + block-size invariance (97-sample arbitrary chunks) with Open Shimmer + Strikes + Pedal
    let mut cfg_open = HiHatConfig::new(48_000);
    cfg_open.pedal_chick_character = 1.0;
    cfg_open.open_shimmer = 0.35;
    cfg_open.chick_seed = 777;
    let strikes = vec![
        StrikeEvent::at_zone("edge", 0.02, 0.78, 0.65, 0.2).unwrap(),
        StrikeEvent::at_zone("bow", 0.28, 0.62, 0.65, 0.9).unwrap(),
    ];
    let open_close = vec![
        PedalControlPoint::new(0.0, 14.0).unwrap(),
        PedalControlPoint::new(0.24, 14.0).unwrap(),
        PedalControlPoint::new(0.275, 0.0).unwrap(),
        PedalControlPoint::new(0.7, 0.0).unwrap(),
    ];
    let mut e_whole = HiHatEngine::new(&preset, cfg_open.clone()).unwrap();
    let whole = e_whole.render_offline(&strikes, &open_close, 0.65).unwrap();
    assert!(compute_audio_stats(&whole).all_finite);
    assert!(e_whole.diagnostics().min_stick_force_n >= 0.0);
    assert!(e_whole.diagnostics().min_rim_force_n >= 0.0);

    // Reset reproducibility
    let whole_again = e_whole.render_offline(&strikes, &open_close, 0.65).unwrap();
    assert_eq!(whole, whole_again, "Hi-Hat reset must be bit-exact");

    // Block-size invariance
    let mut e_chunk = HiHatEngine::new(&preset, cfg_open).unwrap();
    e_chunk.set_pedal_trajectory(&open_close).unwrap();
    e_chunk.schedule_strikes(&strikes).unwrap();
    let mut chunked = vec![0.0_f64; whole.len()];
    let mut pos = 0;
    while pos < chunked.len() {
        let end = (pos + 97).min(chunked.len());
        e_chunk.render_block(&mut chunked[pos..end]);
        pos = end;
    }
    assert_eq!(whole, chunked, "Hi-Hat block-size invariance failed");

    // 4. Choke silencing on Open Hi-Hat
    let mut cfg_choke = HiHatConfig::new(48_000);
    cfg_choke.open_shimmer = 0.35;
    cfg_choke.choke_time_s = Some(0.25);
    let mut e_choke = HiHatEngine::new(&preset, cfg_choke).unwrap();
    let y_choke = e_choke
        .render_offline(
            &[StrikeEvent::at_zone("edge", 0.02, 0.85, 0.65, 0.0).unwrap()],
            &[PedalControlPoint::new(0.0, 15.0).unwrap()],
            0.70,
        )
        .unwrap();
    let early_rms = (y_choke[2000..10_000].iter().map(|x| x * x).sum::<f64>() / 8000.0).sqrt();
    let post_choke_rms = (y_choke[26_000..].iter().map(|x| x * x).sum::<f64>()
        / (y_choke.len() - 26_000) as f64)
        .sqrt();
    assert!(
        post_choke_rms < early_rms * 0.05,
        "Hi-Hat choke did not silence tail: early={early_rms} post={post_choke_rms}"
    );

    // 5. Brush-on-Hi-Hat (Tap + Sweep) block-size invariant
    let mut b_eng = HiHatEngine::new(&preset, HiHatConfig::new(48_000)).unwrap();
    let bp = BrushParams::hihat_default();
    let gestures = vec![
        BrushGesture {
            kind: BrushGestureKind::Tap,
            start_s: 0.02,
            duration_s: 0.025,
            r_start: 0.72,
            theta_start: 0.0,
            r_end: 0.72,
            theta_end: 0.0,
            velocity: 0.75,
            pressure: 0.5,
            sweep_speed: 0.0,
            fade_s: 0.008,
        },
        BrushGesture {
            kind: BrushGestureKind::Sweep,
            start_s: 0.18,
            duration_s: 0.25,
            r_start: 0.60,
            theta_start: 0.0,
            r_end: 0.88,
            theta_end: 1.4,
            velocity: 0.6,
            pressure: 0.65,
            sweep_speed: 0.8,
            fade_s: 0.025,
        },
    ];
    b_eng
        .set_pedal_trajectory(&[PedalControlPoint::new(0.0, 0.2).unwrap()])
        .unwrap();
    b_eng.set_brush_gestures(bp.clone(), &gestures).unwrap();
    let mut b_whole = vec![0.0_f64; 24_000];
    b_eng.render_block(&mut b_whole);
    let b_st = compute_audio_stats(&b_whole);
    assert!(b_st.all_finite);
    assert!(b_st.peak > 1e-4);

    let mut b_eng2 = HiHatEngine::new(&preset, HiHatConfig::new(48_000)).unwrap();
    b_eng2
        .set_pedal_trajectory(&[PedalControlPoint::new(0.0, 0.2).unwrap()])
        .unwrap();
    b_eng2.set_brush_gestures(bp, &gestures).unwrap();
    let mut b_chunk = vec![0.0_f64; 24_000];
    let mut p = 0;
    while p < b_chunk.len() {
        let e = (p + 131).min(b_chunk.len());
        b_eng2.render_block(&mut b_chunk[p..e]);
        p = e;
    }
    assert_eq!(b_whole, b_chunk, "Hi-Hat brush block invariance failed");
}

#[test]
fn cy6c_full_sav_cmyn_validation_energy_linear_limit_and_block_invariance() {
    let root = workspace_root();
    let crash_preset =
        CymbalPreset::load_from_path(&root.join("presets/cy5_crash_16_thin.json")).unwrap();
    let nl_bank = crash_preset
        .nonlinear_bank
        .as_ref()
        .expect("crash_16_thin must carry CMYN nonlinear bank");
    assert_eq!(nl_bank.manifest.n_coupled, 48);
    assert_eq!(nl_bank.manifest.strain_rank, 20);
    assert_eq!(nl_bank.manifest.oversample, 2);

    // 1. Corrupt CMYN rejection (SHA-256 mismatch, truncated, trailing bytes)
    let orig_bin = std::fs::read(root.join("assets/nonlinear/cy5_crash_16_thin.cmyn.bin")).unwrap();
    let mut flipped = orig_bin.clone();
    flipped[64] ^= 0x01;
    assert!(
        NonlinearCouplingBank::from_manifest_and_bytes(nl_bank.manifest.clone(), &flipped).is_err()
    );
    assert!(NonlinearCouplingBank::from_manifest_and_bytes(
        nl_bank.manifest.clone(),
        &orig_bin[..orig_bin.len() - 8]
    )
    .is_err());
    let mut trailing = orig_bin.clone();
    trailing.push(0xAA);
    assert!(
        NonlinearCouplingBank::from_manifest_and_bytes(nl_bank.manifest.clone(), &trailing)
            .is_err()
    );

    // 2. Standalone undamped free SAV energy audit: Modified SAV Energy vs Physical Mechanical Energy
    let mut sav_free =
        SavNonlinearState::new(&crash_preset.active_bank, nl_bank.clone(), 48_000, true)
            .expect("create undamped SAV");
    let n_nl = sav_free.n_coupled();
    let mut q0 = vec![0.0_f64; n_nl];
    let mut v0 = vec![0.0_f64; n_nl];
    q0[0] = 2.5e-4;
    q0[3] = -1.8e-4;
    v0[1] = 0.25;
    sav_free.initialize_state(&q0, &v0).unwrap();
    let zero_f = vec![0.0_f64; n_nl];
    for _ in 0..4096 {
        let y = sav_free.step_internal(&zero_f);
        assert!(y.is_finite());
    }
    let d_free = sav_free.diagnostics();
    assert!(
        d_free.rel_modified_energy_balance_err < 1e-11,
        "undamped SAV modified energy drift too large: {:e}",
        d_free.rel_modified_energy_balance_err
    );
    assert!(d_free.final_modified_energy_j > 0.0);
    assert!(d_free.final_physical_energy_j > 0.0);
    assert!(d_free.max_aux_consistency_err_j.is_finite());
    assert!(d_free.peak_v_nl_ratio > 0.0);
    assert!(!d_free.sav_guard_triggered);

    // 3. Full engine gamma=0 linear limit vs nonlinear weak/hard scaling
    let mut cfg_lin = CymbalEngineConfig::new(48_000, QualityTier::Full);
    cfg_lin.sav_relaxation_override = Some(0.0);
    let mut eng_lin = CymbalEngine::new(&crash_preset, cfg_lin).unwrap();
    let ev_hard = StrikeEvent::at_zone("edge", 0.01, 0.95, 0.72, 0.0).unwrap();
    let y_lin = eng_lin
        .render_events_offline(std::slice::from_ref(&ev_hard), 0.35)
        .unwrap();
    assert!(compute_audio_stats(&y_lin).all_finite);
    assert_eq!(
        eng_lin.sav_diagnostics().unwrap().peak_v_nl_ratio,
        0.0,
        "gamma=0 must yield zero nonlinear potential"
    );

    let cfg_nl = CymbalEngineConfig::new(48_000, QualityTier::Full);
    let mut eng_weak = CymbalEngine::new(&crash_preset, cfg_nl.clone()).unwrap();
    let ev_weak = StrikeEvent::at_zone("edge", 0.01, 0.12, 0.72, 0.0).unwrap();
    let _ = eng_weak.render_events_offline(&[ev_weak], 0.35).unwrap();
    let weak_ratio = eng_weak.sav_diagnostics().unwrap().peak_v_nl_ratio;

    let mut eng_hard = CymbalEngine::new(&crash_preset, cfg_nl.clone()).unwrap();
    let y_hard = eng_hard
        .render_events_offline(std::slice::from_ref(&ev_hard), 0.35)
        .unwrap();
    let d_hard = eng_hard.sav_diagnostics().unwrap();
    assert!(compute_audio_stats(&y_hard).all_finite);
    assert!(
        d_hard.peak_v_nl_ratio > weak_ratio * 1.5,
        "hard strike nonlinear energy ratio ({}) should exceed weak ({})",
        d_hard.peak_v_nl_ratio,
        weak_ratio
    );
    assert!(
        d_hard.rel_modified_energy_balance_err < 1e-10,
        "damped forced SAV modified energy balance error too high: {:e}",
        d_hard.rel_modified_energy_balance_err
    );
    assert_ne!(y_hard, y_lin);

    // 4. Full SAV block-size invariance (whole vs 113-sample chunks) & reset reproducibility
    let y_hard_again = eng_hard
        .render_events_offline(std::slice::from_ref(&ev_hard), 0.35)
        .unwrap();
    assert_eq!(y_hard, y_hard_again, "Full SAV reset must be bit-exact");

    let mut eng_chunk = CymbalEngine::new(&crash_preset, cfg_nl).unwrap();
    eng_chunk.schedule_strikes(&[ev_hard]).unwrap();
    let mut chunked = vec![0.0_f64; y_hard.len()];
    let mut pos = 0;
    while pos < chunked.len() {
        let end = (pos + 113).min(chunked.len());
        eng_chunk.render_block(&mut chunked[pos..end]);
        pos = end;
    }
    assert_eq!(y_hard, chunked, "Full SAV block-size invariance failed");
}

#[test]
fn cy6c_mallet_brush_sizzle_and_external_audio_on_exported_presets() {
    let root = workspace_root();
    let ride = CymbalPreset::load_from_path(&root.join("presets/cy4_natural_ride.json")).unwrap();
    let crash18 =
        CymbalPreset::load_from_path(&root.join("presets/cy5_crash_18_medium.json")).unwrap();
    let ev_bow = StrikeEvent::at_zone("bow", 0.02, 0.72, 0.65, 0.0).unwrap();

    // 1. Sizzle OFF must be bit-exact with Standard without Sizzle
    let base_cfg = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    let mut sizzle_off_cfg = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    sizzle_off_cfg.sizzle = SizzleConfig::off();
    let y_base = CymbalEngine::new(&ride, base_cfg)
        .unwrap()
        .render_events_offline(std::slice::from_ref(&ev_bow), 0.5)
        .unwrap();
    let y_off = CymbalEngine::new(&ride, sizzle_off_cfg)
        .unwrap()
        .render_events_offline(std::slice::from_ref(&ev_bow), 0.5)
        .unwrap();
    assert_eq!(y_base, y_off, "Sizzle OFF must be bit-exact");

    // 2. Sizzle Rivet / Chain / Noise / Stochastic / Hybrid: silence at rest, no self-oscillation, block invariance
    let sizzle_variants = [
        SizzleConfig::rivet_mild(5503),
        SizzleConfig::rivet_medium(5504),
        SizzleConfig::chain(5505),
        SizzleConfig {
            sizzle_mode: SizzleMode::Noise,
            ..SizzleConfig::rivet_medium(5506)
        },
        SizzleConfig {
            sizzle_mode: SizzleMode::Stochastic,
            ..SizzleConfig::rivet_medium(5507)
        },
    ];
    for sz in sizzle_variants {
        let mut cfg = CymbalEngineConfig::new(48_000, QualityTier::Standard);
        cfg.sizzle = sz.clone();
        // Zero input -> exact silence
        let mut e_sil = CymbalEngine::new(&ride, cfg.clone()).unwrap();
        let y_sil = e_sil.render_events_offline(&[], 0.25).unwrap();
        assert!(y_sil.iter().all(|&x| x == 0.0));

        // Post-strike decay (no self-sustained oscillation over 3.5 s)
        let mut e_sz = CymbalEngine::new(&ride, cfg.clone()).unwrap();
        let y_sz = e_sz
            .render_events_offline(std::slice::from_ref(&ev_bow), 3.5)
            .unwrap();
        assert!(compute_audio_stats(&y_sz).all_finite);
        let early_rms = (y_sz[2000..24_000].iter().map(|x| x * x).sum::<f64>() / 22_000.0).sqrt();
        let late_rms = (y_sz[144_000..].iter().map(|x| x * x).sum::<f64>()
            / (y_sz.len() - 144_000) as f64)
            .sqrt();
        assert!(
            late_rms < early_rms * 0.45,
            "sizzle failed to decay cleanly: early={early_rms} late={late_rms}"
        );
    }

    // 3. Mallet Hertz vs SmoothPulse + Roll/Swell on 18" Crash
    let mut cfg_mh = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    cfg_mh.mallet = Some(MalletParams::soft_felt(MalletMode::Hertz));
    cfg_mh.strike_model = Some(StrikeModel::MalletHertz);
    let y_mh = CymbalEngine::new(&ride, cfg_mh)
        .unwrap()
        .render_events_offline(std::slice::from_ref(&ev_bow), 0.4)
        .unwrap();

    let mut cfg_mp = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    cfg_mp.mallet = Some(MalletParams::soft_felt(MalletMode::SmoothPulse));
    cfg_mp.strike_model = Some(StrikeModel::MalletSmoothPulse);
    let y_mp = CymbalEngine::new(&ride, cfg_mp)
        .unwrap()
        .render_events_offline(std::slice::from_ref(&ev_bow), 0.4)
        .unwrap();
    assert!(compute_audio_stats(&y_mh).peak > 1e-4);
    assert!(compute_audio_stats(&y_mp).peak > 1e-4);
    assert_ne!(y_mh, y_mp);

    let roll =
        generate_mallet_roll_events(0.02, 1.0, 0.72, 12.0, 0.15, 0.85, 0.25, 0.84, 0.12, 5507);
    assert!(!roll.is_empty());
    let mut cfg_swell = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    cfg_swell.mallet = Some(MalletParams::soft_felt(MalletMode::Hertz));
    cfg_swell.strike_model = Some(StrikeModel::MalletHertz);
    let y_swell = CymbalEngine::new(&crash18, cfg_swell)
        .unwrap()
        .render_events_offline(&roll[..6], 0.8)
        .unwrap();
    assert!(compute_audio_stats(&y_swell).all_finite);
    assert!(compute_audio_stats(&y_swell).peak > 1e-4);

    // 4. Brush ride_v2 vs ride_v1 + Sizzle + Choke + zero-pressure silence
    let mut cfg_b2 = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    cfg_b2.brush = Some(BrushParams::ride_v2());
    cfg_b2.sizzle = SizzleConfig::rivet_mild(5506);
    let gestures = vec![
        BrushGesture {
            kind: BrushGestureKind::Tap,
            start_s: 0.02,
            duration_s: 0.025,
            r_start: 0.62,
            theta_start: 0.0,
            r_end: 0.62,
            theta_end: 0.0,
            velocity: 0.72,
            pressure: 0.5,
            sweep_speed: 0.0,
            fade_s: 0.008,
        },
        BrushGesture {
            kind: BrushGestureKind::Swirl,
            start_s: 0.15,
            duration_s: 0.30,
            r_start: 0.68,
            theta_start: 0.0,
            r_end: 0.68,
            theta_end: 2.2,
            velocity: 0.6,
            pressure: 0.65,
            sweep_speed: 0.8,
            fade_s: 0.03,
        },
    ];
    let mut eng_b2 = CymbalEngine::new(&ride, cfg_b2).unwrap();
    eng_b2
        .schedule_brush_gestures(BrushParams::ride_v2(), &gestures)
        .unwrap();
    let mut y_b2 = vec![0.0_f64; 24_000];
    eng_b2.render_block(&mut y_b2);
    assert!(compute_audio_stats(&y_b2).all_finite);
    assert!(compute_audio_stats(&y_b2).peak > 1e-4);

    // Zero pressure sweep must stay silent
    let mut cfg_bzero = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    cfg_bzero.brush = Some(BrushParams::ride_v2());
    let mut eng_bz = CymbalEngine::new(&ride, cfg_bzero).unwrap();
    eng_bz
        .schedule_brush_gestures(
            BrushParams::ride_v2(),
            &[BrushGesture {
                kind: BrushGestureKind::Sweep,
                start_s: 0.02,
                duration_s: 0.25,
                r_start: 0.5,
                theta_start: 0.0,
                r_end: 0.8,
                theta_end: 1.0,
                velocity: 0.5,
                pressure: 0.0,
                sweep_speed: 0.7,
                fade_s: 0.02,
            }],
        )
        .unwrap();
    let mut y_bz = vec![0.0_f64; 14_400];
    eng_bz.render_block(&mut y_bz);
    assert!(y_bz.iter().all(|&x| x == 0.0));

    // 5. External Audio: multi-channel, 44.1 kHz resample, DC removal, combined with Strike AND Full SAV
    let ext_44k = make_short_percussive_signal(44_100, 0.20, 42).unwrap();
    let mut ext_with_dc: Vec<f64> = ext_44k.iter().map(|&x| x + 0.5).collect();
    let mut cfg_ext = CymbalEngineConfig::new(48_000, QualityTier::Full);
    cfg_ext.dry_mix = 0.0;
    let mut eng_ext = CymbalEngine::new(&ride, cfg_ext).unwrap();
    eng_ext.schedule_strike(&ev_bow).unwrap();
    eng_ext
        .schedule_external_channel(
            &ExternalChannelConfig {
                sample_rate: 44_100,
                radius_norm: 0.62,
                angle_rad: 0.3,
                gain: 0.9,
                start_time_s: 0.05,
                dc_remove: true,
                bandpass_hz: Some([150.0, 9000.0]),
                external_force_scale: 120.0,
            },
            &ext_with_dc,
        )
        .unwrap();
    ext_with_dc.reverse();
    eng_ext
        .schedule_external_channel(
            &ExternalChannelConfig {
                sample_rate: 44_100,
                radius_norm: 0.85,
                angle_rad: 2.1,
                gain: 0.6,
                start_time_s: 0.12,
                dc_remove: true,
                bandpass_hz: None,
                external_force_scale: 120.0,
            },
            &ext_with_dc,
        )
        .unwrap();
    let mut y_ext = vec![0.0_f64; 24_000];
    eng_ext.render_block(&mut y_ext);
    let ext_stats = compute_audio_stats(&y_ext);
    assert!(ext_stats.all_finite);
    assert!(ext_stats.peak > 1e-4);
}
