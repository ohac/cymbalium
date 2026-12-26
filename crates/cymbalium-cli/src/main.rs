//! Cymbalium CLI (CY6d) — inspect/validate presets & mode banks and render 48 kHz / PCM24 / Mono WAVs.
//!
//! Supports Single-Shell Ride / Crash / Plate presets AND Dual-Shell Hi-Hat presets,
//! Stick / Mallet / Brush / External Audio exciters, Stochastic DSP A–E, Rivet / Chain Sizzle,
//! Improved CY5.5 Pedal Chick, Full Nonlinear SAV (`--quality full`), and explicit compute
//! backends (`--backend f64-ref | f64 | f32`).

mod wav_io;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use cymbalium_core::json::{parse_json, JsonValue};
use cymbalium_core::{
    compute_audio_stats, event_uniform_signed, generate_mallet_roll_events,
    make_bandlimited_noise_burst, make_impulse_excitation, make_short_percussive_signal,
    make_sine_sweep_excitation, make_sustained_chord_signal, normalize_audio, parse_events_json,
    reject_unsupported_feature, write_wav_pcm24_mono, AudioStats, BrushGesture, BrushParams,
    ComputeBackend, CymbalEngine, CymbalEngineConfig, CymbalPreset, ExternalChannelConfig,
    HiHatConfig, HiHatEngine, HiHatPreset, MalletMode, MalletParams, PedalControlPoint,
    QualityTier, SizzleConfig, SplitMix64, StochasticConfig, StrikeEvent, StrikeModel,
    Xoshiro256PlusPlus,
};

fn print_usage() {
    eprintln!(
        "Cymbalium CLI ({})\n\
         \n\
         Usage:\n\
         \x20 cymbalium list-presets [--presets-dir <dir>]\n\
         \x20 cymbalium info <preset_or_id_or_mode.json> [--quality <tier>] [--backend <b>] [--stochastic <spec>]\n\
         \x20 cymbalium validate <preset_or_id_or_mode.json>\n\
         \x20 cymbalium render-hit --mode <path_or_id> --out <out.wav> [options]\n\
         \x20 cymbalium render-events --mode <path_or_id> --events <events.json> --out <out.wav> [options]\n\
         \n\
         Examples:\n\
         \x20 cymbalium list-presets\n\
         \x20 cymbalium info cy4_natural_ride --quality standard --backend f32\n\
         \x20 cymbalium render-hit --preset cy5_bright_ride --quality standard --backend f32 --zone bow --out ride.wav\n\
         \x20 cymbalium render-events --preset cy5_crash_16_thin --quality full --backend f64 --events seq.json --out crash.wav\n\
         \n\
         Quality, Backend & Exciter Options:\n\
         \x20 --preset <path_or_id>     Alias for --mode (accepts path or bundled preset ID)\n\
         \x20 --presets-dir <dir>       Override preset search directory\n\
         \x20 --quality <tier>          light (default) | minimal-hertz | standard | full\n\
         \x20 --backend <backend>       f64-ref (default, bit-exact) | f64 (opt) | f32 (SIMD-friendly)\n\
         \x20 --strike-model <model>    unidirectional | hertz | mallet-hertz | mallet-pulse\n\
         \x20 --mallet <spec>           soft_felt | medium_felt | hard_rubber | path.json\n\
         \x20 --mallet-mode <mode>      hertz (default) | smooth_pulse\n\
         \x20 --brush <spec>            ride_v2 | ride_v1 | hihat | path.json\n\
         \x20 --stochastic <spec>       off | mild | medium | strong | drift-only | givens-only |\n\
         \x20                           crash-thin | crash-medium | path.json\n\
         \x20 --sizzle <spec>           off | rivet_mild | rivet_medium | chain | path.json\n\
         \x20 --external-wav <wav>      Excite resonator with external mono/stereo WAV file\n\
         \x20 --external-r <0..1>       External excitation radius (default: 0.62)\n\
         \x20 --external-theta <rad>    External excitation angle (default: 0.0)\n\
         \x20 --external-gain <f64>     External excitation gain (default: 1.0)\n\
         \x20 --external-start <sec>    External excitation onset time (default: 0.0)\n\
         \x20 --dry-mix <f64>           Dry external audio mix (default: 0.0 = wet only)\n\
         \n\
         Hi-Hat Options:\n\
         \x20 --chick <f64>             Pedal chick character: 0.0 (legacy CY5) .. 1.0 (improved CY5.5)\n\
         \x20 --open-shimmer <f64>      Open Hi-Hat shimmer amount (default: 0.0)\n\
         \x20 --chick-seed <u64>        Deterministic seed for Pedal Chick / Open Shimmer\n\
         \x20 --gap-mm <f64>            Constant pedal gap [mm] for render-hit (e.g. -0.18, 0.5, 14.0)\n\
         \n\
         Shared Options:\n\
         \x20 --sr <hz>                 Sample rate in Hz (default: 48000)\n\
         \x20 --block-size <n>          Internal render chunk size (default: 512)\n\
         \x20 --seed <u64>              Set derived stochastic seeds\n\
         \x20 --instrument-seed <u64>   Override instrument_seed\n\
         \x20 --performance-seed <u64>  Override performance_seed\n\
         \x20 --noise-seed <u64>        Override noise_seed\n\
         \x20 --choke <sec>             Hand choke onset time [s]\n\
         \x20 --gain <f64>              Override output gain\n\
         \x20 --contact-ms <f64>        Override unidirectional base contact duration [ms]\n\
         \x20 --adapt-zones             Apply preset zone radius/hardness/bell-trim adaptation\n\
         \x20 --sav-gamma <f64>         Override Full SAV relaxation_factor (e.g. 0.0 for linear limit)\n\
         \x20 --normalize <dBFS>        Also write a peak-normalized copy (e.g. -1.0)\n\
         \x20 --dump-diagnostics <json> Write physical/stochastic/SAV/Hi-Hat/perf diagnostics JSON",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }

    let res = match args[0].as_str() {
        "list-presets" => cmd_list_presets(&args[1..]),
        "info" => cmd_info(&args[1..]),
        "validate" => cmd_validate(&args[1..]),
        "render-hit" => cmd_render_hit(&args[1..]),
        "render-events" => cmd_render_events(&args[1..]),
        "prng-vectors" => cmd_prng_vectors(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(msg) = res {
        eprintln!("error: {msg}");
        process::exit(1);
    }
}

fn find_presets_dir(override_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(d) = override_dir {
        if d.is_dir() {
            return Some(d.to_path_buf());
        }
        return None;
    }
    if let Ok(data_dir) = env::var("CYMBALIUM_DATA_DIR") {
        let p = PathBuf::from(data_dir).join("presets");
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            let nix_share = bin_dir.join("../share/cymbalium/presets");
            if nix_share.is_dir() {
                return Some(nix_share);
            }
            let local_presets = bin_dir.join("../../presets");
            if local_presets.is_dir() {
                return Some(local_presets);
            }
        }
    }
    let cwd_presets = PathBuf::from("presets");
    if cwd_presets.is_dir() {
        return Some(cwd_presets);
    }
    None
}

fn resolve_preset_path(spec: &str, override_dir: Option<&Path>) -> Result<PathBuf, String> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        return Ok(direct);
    }
    if let Some(dir) = find_presets_dir(override_dir) {
        let candidate = dir.join(spec);
        if candidate.is_file() {
            return Ok(candidate);
        }
        if !spec.ends_with(".json") {
            let with_ext = dir.join(format!("{spec}.json"));
            if with_ext.is_file() {
                return Ok(with_ext);
            }
        }
    }
    Err(format!(
        "could not resolve preset or mode path '{spec}' (try 'cymbalium list-presets' or pass --presets-dir)"
    ))
}

fn cmd_list_presets(args: &[String]) -> Result<(), String> {
    let mut dir_override: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--presets-dir" => {
                dir_override = Some(PathBuf::from(next_val(args, &mut i, "--presets-dir")?))
            }
            other => return Err(format!("unknown option '{other}' for list-presets")),
        }
        i += 1;
    }
    let dir = find_presets_dir(dir_override.as_deref()).ok_or_else(|| {
        "no preset directory found (set CYMBALIUM_DATA_DIR or pass --presets-dir)".to_string()
    })?;
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .map_err(|e| format!("failed to read presets dir '{}': {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    entries.sort();

    println!("Presets directory: {}", dir.display());
    println!(
        "{:<24} {:<10} {:<14} {:<6} DISPLAY NAME",
        "ID", "FAMILY", "CAPABILITIES", "SAV"
    );
    for p in entries {
        let text = match fs::read_to_string(&p) {
            Ok(t) => t,
            Err(_) => continue,
        };
        let val = match parse_json(&text) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let id = val
            .opt_str("preset_id")
            .ok()
            .flatten()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            });
        let display = val.opt_str("display_name").ok().flatten().unwrap_or("-");
        let is_hh = val.get("top_mode_manifest").is_some();
        let family = if is_hh {
            "hihat"
        } else {
            val.opt_str("family").ok().flatten().unwrap_or("cymbal")
        };
        let has_sav = val.get("nonlinear_manifest").is_some();
        let caps = if is_hh {
            "dual-shell"
        } else if val.get("base_mode_manifest").is_some() {
            "light/min/std"
        } else {
            "light/std"
        };
        println!(
            "{:<24} {:<10} {:<14} {:<6} {}",
            id,
            family,
            caps,
            if has_sav { "yes" } else { "no" },
            display
        );
    }
    Ok(())
}

fn is_hihat_preset_file(path: &Path) -> Result<bool, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let val = parse_json(&text).map_err(|e| e.to_string())?;
    Ok(val.get("top_mode_manifest").is_some())
}

fn load_stochastic_spec(spec: &str) -> Result<StochasticConfig, String> {
    if spec.ends_with(".json") || Path::new(spec).is_file() {
        let text = fs::read_to_string(spec)
            .map_err(|e| format!("failed to read stochastic config '{spec}': {e}"))?;
        let val = parse_json(&text).map_err(|e| e.to_string())?;
        StochasticConfig::from_json(&val).map_err(|e| e.to_string())
    } else {
        StochasticConfig::from_preset_name(spec).map_err(|e| e.to_string())
    }
}

fn load_sizzle_spec(spec: &str) -> Result<SizzleConfig, String> {
    if spec.ends_with(".json") || Path::new(spec).is_file() {
        let text = fs::read_to_string(spec)
            .map_err(|e| format!("failed to read sizzle config '{spec}': {e}"))?;
        let val = parse_json(&text).map_err(|e| e.to_string())?;
        SizzleConfig::from_json(&val).map_err(|e| e.to_string())
    } else {
        SizzleConfig::from_preset_name(spec).map_err(|e| e.to_string())
    }
}

fn load_mallet_spec(spec: &str, mode: MalletMode) -> Result<MalletParams, String> {
    if spec.ends_with(".json") || Path::new(spec).is_file() {
        let text = fs::read_to_string(spec)
            .map_err(|e| format!("failed to read mallet config '{spec}': {e}"))?;
        let val = parse_json(&text).map_err(|e| e.to_string())?;
        MalletParams::from_json(&val).map_err(|e| e.to_string())
    } else {
        MalletParams::from_preset_name(spec, mode).map_err(|e| e.to_string())
    }
}

fn load_brush_spec(spec: &str) -> Result<BrushParams, String> {
    if spec.ends_with(".json") || Path::new(spec).is_file() {
        let text = fs::read_to_string(spec)
            .map_err(|e| format!("failed to read brush config '{spec}': {e}"))?;
        let val = parse_json(&text).map_err(|e| e.to_string())?;
        BrushParams::from_json(&val).map_err(|e| e.to_string())
    } else {
        BrushParams::from_preset_name(spec).map_err(|e| e.to_string())
    }
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let path_str = args
        .first()
        .ok_or_else(|| "usage: cymbalium info <preset_or_id_or_mode.json>".to_string())?;
    let mut quality = QualityTier::Standard;
    let mut backend = ComputeBackend::F64Reference;
    let mut stoch = StochasticConfig::off();
    let mut presets_dir: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--quality" => {
                quality = QualityTier::parse(next_val(args, &mut i, "--quality")?)
                    .map_err(|e| e.to_string())?;
            }
            "--backend" => {
                backend = ComputeBackend::parse(next_val(args, &mut i, "--backend")?)
                    .map_err(|e| e.to_string())?;
            }
            "--stochastic" => {
                stoch = load_stochastic_spec(next_val(args, &mut i, "--stochastic")?)?;
            }
            "--presets-dir" => {
                presets_dir = Some(PathBuf::from(next_val(args, &mut i, "--presets-dir")?));
            }
            other => return Err(format!("unknown option '{other}' for info")),
        }
        i += 1;
    }
    let path = resolve_preset_path(path_str, presets_dir.as_deref())?;

    if is_hihat_preset_file(&path)? {
        let hh = HiHatPreset::load_from_path(&path).map_err(|e| e.to_string())?;
        let st = hh.top_bank.validate().map_err(|e| e.to_string())?;
        let sb = hh.bottom_bank.validate().map_err(|e| e.to_string())?;
        let mut hh_cfg = HiHatConfig::new(48_000);
        hh_cfg.backend = backend;
        let eng = HiHatEngine::new(&hh, hh_cfg).map_err(|e| e.to_string())?;
        println!("Preset ID         : {}", hh.preset_id);
        println!("Display Name      : {}", hh.display_name);
        println!("Family            : hihat (Dual-Shell)");
        println!(
            "Top Bank          : {} ({} modes, f=[{:.1}, {:.1}] Hz, blocks={})",
            st.instrument_id, st.mode_count, st.min_freq_hz, st.max_freq_hz, st.mixing_block_count
        );
        println!(
            "Bottom Bank       : {} ({} modes, f=[{:.1}, {:.1}] Hz, blocks={})",
            sb.instrument_id, sb.mode_count, sb.min_freq_hz, sb.max_freq_hz, sb.mixing_block_count
        );
        println!(
            "Hi-Hat Coupling   : oversample={}x, rim_points={}, rim_K={:.2e}, tilt={:.2} mm, closed_damp={:.1}/s, air_damp={:.1}/s",
            hh.params.oversample,
            hh.params.num_rim_points,
            hh.params.rim_stiffness_k_hh,
            hh.params.rim_tilt_mm,
            hh.params.closed_extra_damping_1_s,
            hh.params.air_cavity_damping_1_s
        );
        println!(
            "Pedal Chick       : default_character={:.2} (0.0=legacy CY5, 1.0=improved CY5.5)",
            hh.params.default_pedal_chick_character
        );
        println!(
            "Backend / Memory  : backend={}, latency={} smp, tail={:.2} s, mode_bytes={}, state_bytes={}",
            backend.as_str(),
            eng.latency_samples(),
            eng.estimated_tail_s(),
            hh.mode_banks_memory_bytes(),
            eng.dsp_state_bytes()
        );
        println!(
            "Provenance        : license={}",
            hh.top_bank.manifest.provenance.license_status
        );
        return Ok(());
    }

    let preset = CymbalPreset::load_from_path(&path).map_err(|e| e.to_string())?;
    let bank = preset.bank_for_quality(quality);
    let sum = bank.validate().map_err(|e| e.to_string())?;
    let m = &bank.manifest;
    let (latency, tail_s, state_bytes) = {
        let mut cfg = CymbalEngineConfig::new(48_000, quality);
        cfg.backend = backend;
        cfg.stochastic = stoch.clone();
        match CymbalEngine::new(&preset, cfg) {
            Ok(eng) => (
                eng.latency_samples(),
                eng.estimated_tail_s(),
                eng.dsp_state_bytes(),
            ),
            Err(_) => (0, bank.max_t60_s(), 0),
        }
    };
    println!("Preset ID         : {}", preset.preset_id);
    println!("Instrument ID     : {}", m.instrument_id);
    println!("Display Name      : {}", preset.display_name);
    println!("Family            : {}", preset.family);
    println!("Format Version    : {}", m.format_version);
    println!("Mode Count        : {}", sum.mode_count);
    println!(
        "Frequency Range   : {:.2} Hz .. {:.2} Hz",
        sum.min_freq_hz, sum.max_freq_hz
    );
    println!(
        "T60 Decay Range   : {:.3} s .. {:.3} s",
        sum.min_t60_s, sum.max_t60_s
    );
    println!(
        "Spatial Basis     : radial_grid={}, mixing_blocks={}",
        sum.radial_grid_len, sum.mixing_block_count
    );
    println!(
        "Minimal-Hertz Base: {}",
        if preset.base_bank.is_some() {
            "available"
        } else {
            "shared with active bank"
        }
    );
    println!(
        "Full Nonlinear SAV: {}",
        if let Some(nl) = &preset.nonlinear_bank {
            format!(
                "available (CMYN v1: N_nl={}, R={}, ov={}x, gamma={:.2}, C0={:.1}, sha256={}...)",
                nl.manifest.n_coupled,
                nl.manifest.strain_rank,
                nl.manifest.oversample,
                nl.manifest.relaxation_factor,
                nl.manifest.sav_shift_c0,
                &nl.manifest.binary_sha256[..12]
            )
        } else {
            "not bundled for this preset".into()
        }
    );
    println!(
        "Hertz Stick       : mass={:.4} kg, K_base={:.2e}, e={:.2}, v_max={:.2} m/s",
        preset.hertz_stick.stick_mass_kg,
        preset.hertz_stick.contact_stiffness_base,
        preset.hertz_stick.restitution_coeff,
        preset.hertz_stick.max_impact_velocity_m_s
    );
    println!(
        "Active Config     : quality={}, backend={}, stochastic_enabled={}",
        quality.as_str(),
        backend.as_str(),
        stoch.enabled
    );
    println!(
        "Latency / Memory  : latency={} smp, tail={:.2} s, mode_bytes={}, state_bytes={}",
        latency,
        tail_s,
        preset.mode_banks_memory_bytes(),
        state_bytes
    );
    println!(
        "Implemented (CY6d): f64-ref, f64, f32, light, minimal-hertz, standard, full (SAV), stick, mallet, brush, sizzle, external-audio, hihat, stochastic A-E"
    );
    println!("Deferred (CY7)    : Functone Plugin ABI");
    println!(
        "Provenance        : phase={}, license={}",
        m.provenance.origin_phase, m.provenance.license_status
    );
    Ok(())
}

fn cmd_validate(args: &[String]) -> Result<(), String> {
    let path_str = args
        .first()
        .ok_or_else(|| "usage: cymbalium validate <preset_or_id_or_mode.json>".to_string())?;
    let mut presets_dir: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--presets-dir" => {
                presets_dir = Some(PathBuf::from(next_val(args, &mut i, "--presets-dir")?));
            }
            other => return Err(format!("unknown option '{other}' for validate")),
        }
        i += 1;
    }
    let path = resolve_preset_path(path_str, presets_dir.as_deref())?;

    if is_hihat_preset_file(&path)? {
        let hh = HiHatPreset::load_from_path(&path).map_err(|e| e.to_string())?;
        let st = hh.top_bank.validate().map_err(|e| e.to_string())?;
        let sb = hh.bottom_bank.validate().map_err(|e| e.to_string())?;
        hh.params.validate().map_err(|e| e.to_string())?;
        println!(
            "OK: {} (hihat) | top_modes={} (sha256_ok={}) | bottom_modes={} (sha256_ok={})",
            hh.preset_id,
            st.mode_count,
            st.binary_sha256_verified,
            sb.mode_count,
            sb.binary_sha256_verified
        );
        return Ok(());
    }

    let preset = CymbalPreset::load_from_path(&path).map_err(|e| e.to_string())?;
    let sum = preset.active_bank.validate().map_err(|e| e.to_string())?;
    preset.hertz_stick.validate().map_err(|e| e.to_string())?;
    let base_note = if let Some(bb) = &preset.base_bank {
        let bsum = bb.validate().map_err(|e| e.to_string())?;
        format!(
            " | base_modes={} (sha256_ok={})",
            bsum.mode_count, bsum.binary_sha256_verified
        )
    } else {
        String::new()
    };
    let nl_note = if let Some(nl) = &preset.nonlinear_bank {
        nl.validate_against_mode_bank(&preset.active_bank)
            .map_err(|e| e.to_string())?;
        format!(
            " | sav_nl={} (R={}, sha256_ok=true)",
            nl.manifest.n_coupled, nl.manifest.strain_rank
        )
    } else {
        String::new()
    };
    println!(
        "OK: {} | modes={} | f=[{:.1}, {:.1}] Hz | T60=[{:.3}, {:.3}] s | blocks={} | bytes={} | sha256_verified={}{}{}",
        sum.instrument_id,
        sum.mode_count,
        sum.min_freq_hz,
        sum.max_freq_hz,
        sum.min_t60_s,
        sum.max_t60_s,
        sum.mixing_block_count,
        sum.binary_bytes,
        sum.binary_sha256_verified,
        base_note,
        nl_note
    );
    Ok(())
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value after {flag}"))
}

fn parse_f64_arg(s: &str, flag: &str) -> Result<f64, String> {
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("invalid float '{s}' for {flag}"))?;
    if !v.is_finite() {
        return Err(format!("non-finite float '{s}' for {flag}"));
    }
    Ok(v)
}

fn parse_u32_arg(s: &str, flag: &str) -> Result<u32, String> {
    s.parse::<u32>()
        .map_err(|_| format!("invalid integer '{s}' for {flag}"))
}

fn parse_u64_arg(s: &str, flag: &str) -> Result<u64, String> {
    s.parse::<u64>()
        .map_err(|_| format!("invalid unsigned integer '{s}' for {flag}"))
}

struct CliRenderFlags {
    mode_path: Option<PathBuf>,
    mode_spec: Option<String>,
    presets_dir: Option<PathBuf>,
    out_path: Option<PathBuf>,
    sample_rate: u32,
    block_size: usize,
    quality: QualityTier,
    backend: ComputeBackend,
    strike_model: Option<StrikeModel>,
    stochastic: StochasticConfig,
    sizzle: SizzleConfig,
    mallet_spec: Option<String>,
    mallet_mode: MalletMode,
    brush_spec: Option<String>,
    external_wav: Option<PathBuf>,
    external_r: f64,
    external_theta: f64,
    external_gain: f64,
    external_start: f64,
    dry_mix: f64,
    base_seed: Option<u64>,
    inst_seed: Option<u64>,
    perf_seed: Option<u64>,
    noise_seed: Option<u64>,
    gain_override: Option<f64>,
    contact_ms_override: Option<f64>,
    adapt_zones: bool,
    choke_time_s: Option<f64>,
    sav_gamma: Option<f64>,
    chick_char: Option<f64>,
    open_shimmer: Option<f64>,
    chick_seed: Option<u64>,
    gap_mm: Option<f64>,
    norm_dbfs: Option<f64>,
    diag_out: Option<PathBuf>,
}

impl Default for CliRenderFlags {
    fn default() -> Self {
        Self {
            mode_path: None,
            mode_spec: None,
            presets_dir: None,
            out_path: None,
            sample_rate: 48_000,
            block_size: 512,
            quality: QualityTier::Light,
            backend: ComputeBackend::F64Reference,
            strike_model: None,
            stochastic: StochasticConfig::off(),
            sizzle: SizzleConfig::off(),
            mallet_spec: None,
            mallet_mode: MalletMode::Hertz,
            brush_spec: None,
            external_wav: None,
            external_r: 0.62,
            external_theta: 0.0,
            external_gain: 1.0,
            external_start: 0.0,
            dry_mix: 0.0,
            base_seed: None,
            inst_seed: None,
            perf_seed: None,
            noise_seed: None,
            gain_override: None,
            contact_ms_override: None,
            adapt_zones: false,
            choke_time_s: None,
            sav_gamma: None,
            chick_char: None,
            open_shimmer: None,
            chick_seed: None,
            gap_mm: None,
            norm_dbfs: None,
            diag_out: None,
        }
    }
}

impl CliRenderFlags {
    fn try_parse_shared(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--mode" | "--preset" => {
                let spec = next_val(args, i, &args[*i])?.to_string();
                self.mode_spec = Some(spec.clone());
                self.mode_path = Some(PathBuf::from(spec));
            }
            "--presets-dir" => {
                self.presets_dir = Some(PathBuf::from(next_val(args, i, "--presets-dir")?));
            }
            "--backend" => {
                self.backend = ComputeBackend::parse(next_val(args, i, "--backend")?)
                    .map_err(|e| e.to_string())?;
            }
            "--out" => {
                self.out_path = Some(PathBuf::from(next_val(args, i, "--out")?));
            }
            "--sr" => {
                self.sample_rate = parse_u32_arg(next_val(args, i, "--sr")?, "--sr")?;
            }
            "--block-size" => {
                let b = parse_u32_arg(next_val(args, i, "--block-size")?, "--block-size")? as usize;
                if b == 0 {
                    return Err("--block-size must be >= 1".into());
                }
                self.block_size = b;
            }
            "--quality" => {
                self.quality = QualityTier::parse(next_val(args, i, "--quality")?)
                    .map_err(|e| e.to_string())?;
            }
            "--strike-model" => {
                self.strike_model = Some(
                    StrikeModel::parse(next_val(args, i, "--strike-model")?)
                        .map_err(|e| e.to_string())?,
                );
            }
            "--stochastic" => {
                self.stochastic = load_stochastic_spec(next_val(args, i, "--stochastic")?)?;
            }
            "--sizzle" => {
                self.sizzle = load_sizzle_spec(next_val(args, i, "--sizzle")?)?;
            }
            "--mallet" => {
                self.mallet_spec = Some(next_val(args, i, "--mallet")?.to_string());
            }
            "--mallet-mode" => {
                self.mallet_mode = MalletMode::parse(next_val(args, i, "--mallet-mode")?)
                    .map_err(|e| e.to_string())?;
            }
            "--brush" => {
                self.brush_spec = Some(next_val(args, i, "--brush")?.to_string());
            }
            "--external-wav" => {
                self.external_wav = Some(PathBuf::from(next_val(args, i, "--external-wav")?));
            }
            "--external-r" => {
                self.external_r =
                    parse_f64_arg(next_val(args, i, "--external-r")?, "--external-r")?;
            }
            "--external-theta" => {
                self.external_theta =
                    parse_f64_arg(next_val(args, i, "--external-theta")?, "--external-theta")?;
            }
            "--external-gain" => {
                self.external_gain =
                    parse_f64_arg(next_val(args, i, "--external-gain")?, "--external-gain")?;
            }
            "--external-start" => {
                self.external_start =
                    parse_f64_arg(next_val(args, i, "--external-start")?, "--external-start")?;
            }
            "--dry-mix" => {
                self.dry_mix = parse_f64_arg(next_val(args, i, "--dry-mix")?, "--dry-mix")?;
            }
            "--seed" => {
                self.base_seed = Some(parse_u64_arg(next_val(args, i, "--seed")?, "--seed")?);
            }
            "--instrument-seed" => {
                self.inst_seed = Some(parse_u64_arg(
                    next_val(args, i, "--instrument-seed")?,
                    "--instrument-seed",
                )?);
            }
            "--performance-seed" => {
                self.perf_seed = Some(parse_u64_arg(
                    next_val(args, i, "--performance-seed")?,
                    "--performance-seed",
                )?);
            }
            "--noise-seed" => {
                self.noise_seed = Some(parse_u64_arg(
                    next_val(args, i, "--noise-seed")?,
                    "--noise-seed",
                )?);
            }
            "--gain" => {
                self.gain_override = Some(parse_f64_arg(next_val(args, i, "--gain")?, "--gain")?);
            }
            "--contact-ms" => {
                self.contact_ms_override = Some(parse_f64_arg(
                    next_val(args, i, "--contact-ms")?,
                    "--contact-ms",
                )?);
            }
            "--adapt-zones" => {
                self.adapt_zones = true;
            }
            "--choke" => {
                self.choke_time_s = Some(parse_f64_arg(next_val(args, i, "--choke")?, "--choke")?);
            }
            "--sav-gamma" => {
                self.sav_gamma = Some(parse_f64_arg(
                    next_val(args, i, "--sav-gamma")?,
                    "--sav-gamma",
                )?);
            }
            "--chick" => {
                self.chick_char = Some(parse_f64_arg(next_val(args, i, "--chick")?, "--chick")?);
            }
            "--open-shimmer" => {
                self.open_shimmer = Some(parse_f64_arg(
                    next_val(args, i, "--open-shimmer")?,
                    "--open-shimmer",
                )?);
            }
            "--chick-seed" => {
                self.chick_seed = Some(parse_u64_arg(
                    next_val(args, i, "--chick-seed")?,
                    "--chick-seed",
                )?);
            }
            "--gap-mm" => {
                self.gap_mm = Some(parse_f64_arg(next_val(args, i, "--gap-mm")?, "--gap-mm")?);
            }
            "--normalize" => {
                self.norm_dbfs = Some(parse_f64_arg(
                    next_val(args, i, "--normalize")?,
                    "--normalize",
                )?);
            }
            "--dump-diagnostics" => {
                self.diag_out = Some(PathBuf::from(next_val(args, i, "--dump-diagnostics")?));
            }
            "--clap" | "--vst3" | "--gui" | "--functone-abi" => {
                let feat = args[*i].trim_start_matches("--");
                reject_unsupported_feature(feat).map_err(|e| e.to_string())?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn apply_seeds(&mut self) {
        if let Some(b) = self.base_seed {
            self.stochastic.instrument_seed = b.wrapping_add(101);
            self.stochastic.performance_seed = b.wrapping_add(202);
            self.stochastic.noise_seed = b.wrapping_add(303);
        }
        if let Some(s) = self.inst_seed {
            self.stochastic.instrument_seed = s;
        }
        if let Some(s) = self.perf_seed {
            self.stochastic.performance_seed = s;
        }
        if let Some(s) = self.noise_seed {
            self.stochastic.noise_seed = s;
        }
    }
}

/// Extended CY6c performance sequence parsed from JSON.
struct ExtendedSequence {
    duration_s: Option<f64>,
    adapt_zones: bool,
    choke_time_s: Option<f64>,
    events: Vec<StrikeEvent>,
    pedal_points: Vec<PedalControlPoint>,
    brush_gestures: Vec<BrushGesture>,
    mallet: Option<MalletParams>,
    brush: Option<BrushParams>,
    sizzle: Option<SizzleConfig>,
    stochastic: Option<StochasticConfig>,
    chick_char: Option<f64>,
    open_shimmer: Option<f64>,
    chick_seed: Option<u64>,
    dry_mix: Option<f64>,
    external_channels: Vec<(ExternalChannelConfig, Vec<f64>)>,
}

fn parse_extended_sequence(path: &Path, sr_default: u32) -> Result<ExtendedSequence, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let val = parse_json(&text).map_err(|e| e.to_string())?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

    // Bare array -> plain CY6a/CY6b StrikeEvent list
    if val.as_array().is_some() {
        let basic = parse_events_json(&text).map_err(|e| e.to_string())?;
        return Ok(ExtendedSequence {
            duration_s: basic.duration_s,
            adapt_zones: basic.adapt_zones,
            choke_time_s: None,
            events: basic.events,
            pedal_points: Vec::new(),
            brush_gestures: Vec::new(),
            mallet: None,
            brush: None,
            sizzle: None,
            stochastic: None,
            chick_char: None,
            open_shimmer: None,
            chick_seed: None,
            dry_mix: None,
            external_channels: Vec::new(),
        });
    }

    let duration_s = val.opt_f64("duration_s").map_err(|e| e.to_string())?;
    let adapt_zones = val
        .opt_bool("adapt_zones")
        .map_err(|e| e.to_string())?
        .unwrap_or(false);
    let choke_time_s = val.opt_f64("choke_time_s").map_err(|e| e.to_string())?;
    let chick_char = val
        .opt_f64("pedal_chick_character")
        .map_err(|e| e.to_string())?;
    let open_shimmer = val.opt_f64("open_shimmer").map_err(|e| e.to_string())?;
    let chick_seed = val.opt_u64("chick_seed").map_err(|e| e.to_string())?;
    let dry_mix = val.opt_f64("dry_mix").map_err(|e| e.to_string())?;

    let mallet = match val.get("mallet") {
        Some(obj) if obj.as_object().is_some() => {
            Some(MalletParams::from_json(obj).map_err(|e| e.to_string())?)
        }
        _ => None,
    };
    let brush = match val.get("brush") {
        Some(obj) if obj.as_object().is_some() => {
            Some(BrushParams::from_json(obj).map_err(|e| e.to_string())?)
        }
        _ => None,
    };
    let sizzle = match val.get("sizzle") {
        Some(obj) if obj.as_object().is_some() => {
            Some(SizzleConfig::from_json(obj).map_err(|e| e.to_string())?)
        }
        _ => None,
    };
    let stochastic = match val.get("stochastic") {
        Some(obj) if obj.as_object().is_some() => {
            Some(StochasticConfig::from_json(obj).map_err(|e| e.to_string())?)
        }
        _ => None,
    };

    let mut events = Vec::new();
    if val.get("events").is_some() {
        let basic = parse_events_json(&text).map_err(|e| e.to_string())?;
        events.extend(basic.events);
    }

    // Optional procedural mallet_roll generator block
    if let Some(roll) = val.get("mallet_roll") {
        if roll.as_object().is_some() {
            let start_s = roll
                .opt_f64("start_s")
                .map_err(|e| e.to_string())?
                .unwrap_or(0.04);
            let roll_dur = roll
                .opt_f64("roll_duration_s")
                .map_err(|e| e.to_string())?
                .unwrap_or(2.6);
            let peak_f = roll
                .opt_f64("peak_time_frac")
                .map_err(|e| e.to_string())?
                .unwrap_or(0.68);
            let hps = roll
                .opt_f64("hits_per_sec")
                .map_err(|e| e.to_string())?
                .unwrap_or(16.5);
            let v_min = roll
                .opt_f64("min_velocity")
                .map_err(|e| e.to_string())?
                .unwrap_or(0.14);
            let v_pk = roll
                .opt_f64("peak_velocity")
                .map_err(|e| e.to_string())?
                .unwrap_or(0.88);
            let v_end = roll
                .opt_f64("end_velocity")
                .map_err(|e| e.to_string())?
                .unwrap_or(0.10);
            let rad = roll
                .opt_f64("radius_norm")
                .map_err(|e| e.to_string())?
                .unwrap_or(0.86);
            let hard = roll
                .opt_f64("mallet_hardness")
                .map_err(|e| e.to_string())?
                .unwrap_or(0.12);
            let seed = roll
                .opt_u64("seed")
                .map_err(|e| e.to_string())?
                .unwrap_or(5510);
            events.extend(generate_mallet_roll_events(
                start_s, roll_dur, peak_f, hps, v_min, v_pk, v_end, rad, hard, seed,
            ));
        }
    }

    let mut pedal_points = Vec::new();
    if let Some(parr) = val.get("pedal").and_then(JsonValue::as_array) {
        for item in parr {
            pedal_points.push(PedalControlPoint::from_json(item).map_err(|e| e.to_string())?);
        }
    }

    let mut brush_gestures = Vec::new();
    if let Some(garr) = val.get("brush_gestures").and_then(JsonValue::as_array) {
        for item in garr {
            brush_gestures.push(BrushGesture::from_json(item).map_err(|e| e.to_string())?);
        }
    }

    let mut external_channels = Vec::new();
    if let Some(earr) = val.get("external_channels").and_then(JsonValue::as_array) {
        for item in earr {
            let mut ch_cfg = ExternalChannelConfig::from_json(item).map_err(|e| e.to_string())?;
            let samples = if let Some(wav_rel) =
                item.opt_str("wav_path").map_err(|e| e.to_string())?
            {
                let (s, sr_wav) = wav_io::read_wav_mono_f64(&base_dir.join(wav_rel))?;
                ch_cfg.sample_rate = sr_wav;
                s
            } else if let Some(sig_kind) = item.opt_str("signal").map_err(|e| e.to_string())? {
                ch_cfg.sample_rate = sr_default;
                let sig_dur = item
                    .opt_f64("signal_duration_s")
                    .map_err(|e| e.to_string())?
                    .unwrap_or(0.5);
                let seed = item
                    .opt_u64("seed")
                    .map_err(|e| e.to_string())?
                    .unwrap_or(5501);
                match sig_kind {
                    "impulse" => make_impulse_excitation(sr_default, sig_dur),
                    "sine_sweep" => {
                        let f0 = item
                            .opt_f64("f_start_hz")
                            .map_err(|e| e.to_string())?
                            .unwrap_or(120.0);
                        let f1 = item
                            .opt_f64("f_end_hz")
                            .map_err(|e| e.to_string())?
                            .unwrap_or(10_000.0);
                        make_sine_sweep_excitation(sr_default, sig_dur, f0, f1)
                    }
                    "noise_burst" => {
                        let flo = item
                            .opt_f64("f_lo_hz")
                            .map_err(|e| e.to_string())?
                            .unwrap_or(1200.0);
                        let fhi = item
                            .opt_f64("f_hi_hz")
                            .map_err(|e| e.to_string())?
                            .unwrap_or(9000.0);
                        make_bandlimited_noise_burst(sr_default, sig_dur, flo, fhi, seed)
                            .map_err(|e| e.to_string())?
                    }
                    "percussive" => make_short_percussive_signal(sr_default, sig_dur, seed)
                        .map_err(|e| e.to_string())?,
                    "chord" => make_sustained_chord_signal(sr_default, sig_dur),
                    other => return Err(format!("unknown external synthetic signal '{other}'")),
                }
            } else {
                return Err("external_channels entry must specify 'wav_path' or 'signal'".into());
            };
            external_channels.push((ch_cfg, samples));
        }
    }

    Ok(ExtendedSequence {
        duration_s,
        adapt_zones,
        choke_time_s,
        events,
        pedal_points,
        brush_gestures,
        mallet,
        brush,
        sizzle,
        stochastic,
        chick_char,
        open_shimmer,
        chick_seed,
        dry_mix,
        external_channels,
    })
}

fn cmd_render_hit(args: &[String]) -> Result<(), String> {
    let mut f = CliRenderFlags::default();
    let mut zone: Option<String> = Some("bow".into());
    let mut r_override: Option<f64> = None;
    let mut theta = 0.0_f64;
    let mut velocity = 0.75_f64;
    let mut hardness = 0.65_f64;
    let mut time_s = 0.02_f64;
    let mut duration_s = 3.5_f64;

    let mut i = 0;
    while i < args.len() {
        if f.try_parse_shared(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--zone" => zone = Some(next_val(args, &mut i, "--zone")?.to_string()),
            "--r" => r_override = Some(parse_f64_arg(next_val(args, &mut i, "--r")?, "--r")?),
            "--theta" => theta = parse_f64_arg(next_val(args, &mut i, "--theta")?, "--theta")?,
            "--velocity" => {
                velocity = parse_f64_arg(next_val(args, &mut i, "--velocity")?, "--velocity")?
            }
            "--hardness" => {
                hardness = parse_f64_arg(next_val(args, &mut i, "--hardness")?, "--hardness")?
            }
            "--time" => time_s = parse_f64_arg(next_val(args, &mut i, "--time")?, "--time")?,
            "--duration" => {
                duration_s = parse_f64_arg(next_val(args, &mut i, "--duration")?, "--duration")?
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    f.apply_seeds();
    let ev = match r_override {
        Some(r) => StrikeEvent::new(time_s, r, theta, velocity, hardness, None)
            .map_err(|e| e.to_string())?,
        None => StrikeEvent::at_zone(
            zone.as_deref().unwrap_or("bow"),
            time_s,
            velocity,
            hardness,
            theta,
        )
        .map_err(|e| e.to_string())?,
    };

    let pedal_pts = if let Some(g) = f.gap_mm {
        vec![PedalControlPoint::new(0.0, g).map_err(|e| e.to_string())?]
    } else {
        Vec::new()
    };

    execute_render(&f, &[ev], &pedal_pts, &[], &[], duration_s)
}

fn cmd_render_events(args: &[String]) -> Result<(), String> {
    let mut f = CliRenderFlags::default();
    let mut events_path: Option<PathBuf> = None;
    let mut duration_override: Option<f64> = None;

    let mut i = 0;
    while i < args.len() {
        if f.try_parse_shared(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--events" => events_path = Some(PathBuf::from(next_val(args, &mut i, "--events")?)),
            "--duration" => {
                duration_override = Some(parse_f64_arg(
                    next_val(args, &mut i, "--duration")?,
                    "--duration",
                )?)
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let events_path = events_path.ok_or_else(|| "missing required --events <json>".to_string())?;
    let seq = parse_extended_sequence(&events_path, f.sample_rate)?;

    if !f.stochastic.enabled {
        if let Some(sc) = seq.stochastic {
            f.stochastic = sc;
        }
    }
    if !f.sizzle.is_active() {
        if let Some(sz) = seq.sizzle {
            f.sizzle = sz;
        }
    }
    if f.choke_time_s.is_none() {
        f.choke_time_s = seq.choke_time_s;
    }
    if f.chick_char.is_none() {
        f.chick_char = seq.chick_char;
    }
    if f.open_shimmer.is_none() {
        f.open_shimmer = seq.open_shimmer;
    }
    if f.chick_seed.is_none() {
        f.chick_seed = seq.chick_seed;
    }
    if f.dry_mix == 0.0 {
        if let Some(dm) = seq.dry_mix {
            f.dry_mix = dm;
        }
    }
    f.adapt_zones = f.adapt_zones || seq.adapt_zones;
    f.apply_seeds();

    let last_t = seq
        .events
        .iter()
        .map(|e| e.time_s)
        .chain(seq.brush_gestures.iter().map(|g| g.start_s + g.duration_s))
        .chain(seq.pedal_points.iter().map(|p| p.time_s))
        .fold(0.0_f64, f64::max);
    let duration_s = duration_override.or(seq.duration_s).unwrap_or(last_t + 3.5);

    // Override mallet / brush from JSON if not set on CLI
    let mut mallet_override = seq.mallet;
    if let Some(spec) = &f.mallet_spec {
        mallet_override = Some(load_mallet_spec(spec, f.mallet_mode)?);
    }
    let mut brush_override = seq.brush;
    if let Some(spec) = &f.brush_spec {
        brush_override = Some(load_brush_spec(spec)?);
    }

    execute_render_full(
        &f,
        &seq.events,
        &seq.pedal_points,
        &seq.brush_gestures,
        &seq.external_channels,
        mallet_override,
        brush_override,
        duration_s,
    )
}

fn execute_render(
    f: &CliRenderFlags,
    events: &[StrikeEvent],
    pedal_points: &[PedalControlPoint],
    brush_gestures: &[BrushGesture],
    ext_channels: &[(ExternalChannelConfig, Vec<f64>)],
    duration_s: f64,
) -> Result<(), String> {
    let mallet = match &f.mallet_spec {
        Some(s) => Some(load_mallet_spec(s, f.mallet_mode)?),
        None => None,
    };
    let brush = match &f.brush_spec {
        Some(s) => Some(load_brush_spec(s)?),
        None => None,
    };
    execute_render_full(
        f,
        events,
        pedal_points,
        brush_gestures,
        ext_channels,
        mallet,
        brush,
        duration_s,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_render_full(
    f: &CliRenderFlags,
    events: &[StrikeEvent],
    pedal_points: &[PedalControlPoint],
    brush_gestures: &[BrushGesture],
    ext_channels: &[(ExternalChannelConfig, Vec<f64>)],
    mallet: Option<MalletParams>,
    brush: Option<BrushParams>,
    duration_s: f64,
) -> Result<(), String> {
    let mode_path = match (&f.mode_spec, &f.mode_path) {
        (Some(spec), _) => resolve_preset_path(spec, f.presets_dir.as_deref())?,
        (None, Some(p)) => p.clone(),
        (None, None) => return Err("missing required --mode <path>".to_string()),
    };
    let mode_path = &mode_path;
    let out_path = f
        .out_path
        .as_ref()
        .ok_or_else(|| "missing required --out <wav>".to_string())?;

    let n_samples = (duration_s * (f.sample_rate as f64)).round_ties_even() as usize;

    // Auto-dispatch Dual-Shell Hi-Hat vs Single-Shell Cymbal
    if is_hihat_preset_file(mode_path)? {
        if f.quality == QualityTier::Full {
            return Err(
                "quality 'full' nonlinear SAV is not applicable to Dual-Shell Hi-Hat".into(),
            );
        }
        let t_load = Instant::now();
        let hh_preset = HiHatPreset::load_from_path(mode_path).map_err(|e| e.to_string())?;
        let mut hh_cfg = HiHatConfig::new(f.sample_rate);
        hh_cfg.backend = f.backend;
        hh_cfg.pedal_chick_character = f
            .chick_char
            .unwrap_or(hh_preset.params.default_pedal_chick_character);
        hh_cfg.open_shimmer = f
            .open_shimmer
            .unwrap_or(hh_preset.params.default_open_shimmer);
        if let Some(sd) = f.chick_seed {
            hh_cfg.chick_seed = sd;
        }
        hh_cfg.choke_time_s = f.choke_time_s;
        hh_cfg.output_gain_override = f.gain_override;

        let mut eng = HiHatEngine::new(&hh_preset, hh_cfg).map_err(|e| e.to_string())?;
        let load_time_s = t_load.elapsed().as_secs_f64();
        let t0 = Instant::now();
        eng.set_pedal_trajectory(pedal_points)
            .map_err(|e| e.to_string())?;
        eng.schedule_strikes(events).map_err(|e| e.to_string())?;
        if !brush_gestures.is_empty() {
            let bp = brush.unwrap_or_else(BrushParams::hihat_default);
            eng.set_brush_gestures(bp, brush_gestures)
                .map_err(|e| e.to_string())?;
        }

        let mut audio = vec![0.0_f64; n_samples];
        let mut pos = 0;
        while pos < n_samples {
            let end = (pos + f.block_size).min(n_samples);
            eng.render_block(&mut audio[pos..end]);
            pos = end;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        write_wav_pcm24_mono(out_path, &audio, f.sample_rate).map_err(|e| e.to_string())?;
        let stats = compute_audio_stats(&audio);
        let rtf = if duration_s > 0.0 {
            elapsed_s / duration_s
        } else {
            0.0
        };
        maybe_write_normalized(out_path, &audio, f.sample_rate, f.norm_dbfs)?;
        if let Some(dp) = &f.diag_out {
            write_hihat_diagnostics_json(
                dp,
                &hh_preset.preset_id,
                &eng,
                f.backend,
                load_time_s,
                elapsed_s,
                rtf,
                hh_preset.mode_banks_memory_bytes(),
                &stats,
            )?;
        }
        println!(
            "Rendered {} | id={} (hihat) | backend={} | modes={}+{} | sr={} Hz | dur={:.3} s | load={:.4} s | time={:.4} s | RTF={:.4}x | peak={:.2} dBFS | rms={:.2} dBFS | rim_impacts={} | chicks={}",
            out_path.display(),
            hh_preset.preset_id,
            f.backend.as_str(),
            eng.top_mode_count(),
            eng.bottom_mode_count(),
            f.sample_rate,
            duration_s,
            load_time_s,
            elapsed_s,
            rtf,
            stats.peak_dbfs,
            stats.rms_dbfs,
            eng.diagnostics().total_rim_impacts,
            eng.diagnostics().chick_events_detected
        );
        return Ok(());
    }

    // Single-Shell Cymbal (Ride / Crash / Plate)
    let t_load = Instant::now();
    let preset = CymbalPreset::load_from_path(mode_path).map_err(|e| e.to_string())?;
    let mut cfg = CymbalEngineConfig::new(f.sample_rate, f.quality);
    cfg.backend = f.backend;
    cfg.strike_model = f.strike_model;
    cfg.stochastic = f.stochastic.clone();
    cfg.sizzle = f.sizzle.clone();
    cfg.mallet = mallet;
    cfg.brush = brush.clone();
    cfg.dry_mix = f.dry_mix;
    cfg.output_gain_override = f.gain_override;
    cfg.contact_time_ms_override = f.contact_ms_override;
    cfg.adapt_zones = f.adapt_zones;
    cfg.choke_time_s = f.choke_time_s;
    cfg.sav_relaxation_override = f.sav_gamma;

    let mut engine = CymbalEngine::new(&preset, cfg).map_err(|e| e.to_string())?;
    let load_time_s = t_load.elapsed().as_secs_f64();

    let t0 = Instant::now();
    engine.schedule_strikes(events).map_err(|e| e.to_string())?;
    if !brush_gestures.is_empty() {
        let bp = brush.unwrap_or_else(BrushParams::ride_v2);
        engine
            .schedule_brush_gestures(bp, brush_gestures)
            .map_err(|e| e.to_string())?;
    }
    for (ch_cfg, samples) in ext_channels {
        engine
            .schedule_external_channel(ch_cfg, samples)
            .map_err(|e| e.to_string())?;
    }
    if let Some(wav_p) = &f.external_wav {
        let (samples, sr_wav) = wav_io::read_wav_mono_f64(wav_p)?;
        let ext_cfg = ExternalChannelConfig {
            sample_rate: sr_wav,
            radius_norm: f.external_r,
            angle_rad: f.external_theta,
            gain: f.external_gain,
            start_time_s: f.external_start,
            ..ExternalChannelConfig::default()
        };
        engine
            .schedule_external_channel(&ext_cfg, &samples)
            .map_err(|e| e.to_string())?;
    }

    let mut audio = vec![0.0_f64; n_samples];
    let mut pos = 0;
    while pos < n_samples {
        let end = (pos + f.block_size).min(n_samples);
        engine.render_block(&mut audio[pos..end]);
        pos = end;
    }
    engine.finalize_open_contacts();
    let elapsed_s = t0.elapsed().as_secs_f64();

    write_wav_pcm24_mono(out_path, &audio, f.sample_rate).map_err(|e| e.to_string())?;
    let stats = compute_audio_stats(&audio);
    let rtf = if duration_s > 0.0 {
        elapsed_s / duration_s
    } else {
        0.0
    };
    maybe_write_normalized(out_path, &audio, f.sample_rate, f.norm_dbfs)?;
    if let Some(dp) = &f.diag_out {
        write_diagnostics_json(
            dp,
            &engine,
            load_time_s,
            elapsed_s,
            rtf,
            preset.mode_banks_memory_bytes(),
            &stats,
        )?;
    }

    println!(
        "Rendered {} | id={} | quality={} | backend={} | strike={} | stoch={} | sizzle={} | modes={} (muted={}) | sr={} Hz | dur={:.3} s | load={:.4} s | time={:.4} s | RTF={:.4}x | peak={:.2} dBFS | rms={:.2} dBFS | clipped={}",
        out_path.display(),
        engine.bank().manifest.instrument_id,
        engine.quality().as_str(),
        engine.backend().as_str(),
        engine.strike_model().as_str(),
        if f.stochastic.enabled { "on" } else { "off" },
        if f.sizzle.is_active() { "on" } else { "off" },
        engine.active_mode_count(),
        engine.muted_above_nyquist(),
        f.sample_rate,
        duration_s,
        load_time_s,
        elapsed_s,
        rtf,
        stats.peak_dbfs,
        stats.rms_dbfs,
        stats.clipped
    );
    Ok(())
}

fn maybe_write_normalized(
    out_path: &Path,
    audio: &[f64],
    sample_rate: u32,
    norm_dbfs: Option<f64>,
) -> Result<(), String> {
    if let Some(target_db) = norm_dbfs {
        let stem = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("out");
        let norm_path = out_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("normalized")
            .join(format!("{stem}_norm_{target_db:.0}dBFS.wav"));
        let norm = normalize_audio(audio, target_db);
        write_wav_pcm24_mono(&norm_path, &norm, sample_rate).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn atomic_write_text(path: &Path, s: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, s).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_hihat_diagnostics_json(
    path: &Path,
    preset_id: &str,
    eng: &HiHatEngine,
    backend: ComputeBackend,
    load_time_s: f64,
    elapsed_s: f64,
    rtf: f64,
    mode_bank_bytes: usize,
    stats: &AudioStats,
) -> Result<(), String> {
    let d = eng.diagnostics();
    let s = format!(
        "{{\n  \"instrument_id\": \"{preset_id}\",\n  \"family\": \"hihat\",\n  \"backend\": \"{}\",\n  \"latency_samples\": {},\n  \"estimated_tail_s\": {:.4},\n  \"mode_bank_bytes\": {mode_bank_bytes},\n  \"dsp_state_bytes\": {},\n  \"load_time_s\": {load_time_s:.6},\n  \"render_time_s\": {elapsed_s:.6},\n  \"rtf\": {rtf:.6},\n  \"peak\": {:.9},\n  \"rms\": {:.9},\n  \"all_finite\": {},\n  \"clipped\": {},\n  \"hihat\": {{\n    \"min_stick_force_n\": {:.6},\n    \"min_rim_force_n\": {:.6},\n    \"peak_stick_force_n\": {:.4},\n    \"peak_rim_force_n\": {:.4},\n    \"total_rim_impacts\": {},\n    \"chick_events_detected\": {},\n    \"pedal_chick_character\": {:.3},\n    \"total_rim_impulse_ns\": {:.6},\n    \"total_stick_impulse_ns\": {:.6}\n  }}\n}}\n",
        backend.as_str(),
        eng.latency_samples(),
        eng.estimated_tail_s(),
        eng.dsp_state_bytes(),
        stats.peak,
        stats.rms,
        stats.all_finite,
        stats.clipped,
        d.min_stick_force_n,
        d.min_rim_force_n,
        d.peak_stick_force_n,
        d.peak_rim_force_n,
        d.total_rim_impacts,
        d.chick_events_detected,
        d.pedal_chick_character,
        d.total_rim_impulse_ns,
        d.total_stick_impulse_ns
    );
    atomic_write_text(path, &s)
}

#[allow(clippy::too_many_arguments)]
fn write_diagnostics_json(
    path: &Path,
    engine: &CymbalEngine,
    load_time_s: f64,
    elapsed_s: f64,
    rtf: f64,
    mode_bank_bytes: usize,
    stats: &AudioStats,
) -> Result<(), String> {
    let sd = engine.stochastic_diagnostics();
    let sz = engine.sizzle_diagnostics();
    let br = engine.brush_diagnostics();
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!(
        "  \"instrument_id\": \"{}\",\n",
        engine.bank().manifest.instrument_id
    ));
    s.push_str(&format!(
        "  \"quality\": \"{}\",\n",
        engine.quality().as_str()
    ));
    s.push_str(&format!(
        "  \"backend\": \"{}\",\n",
        engine.backend().as_str()
    ));
    s.push_str(&format!(
        "  \"strike_model\": \"{}\",\n",
        engine.strike_model().as_str()
    ));
    s.push_str(&format!(
        "  \"latency_samples\": {},\n",
        engine.latency_samples()
    ));
    s.push_str(&format!(
        "  \"estimated_tail_s\": {:.4},\n",
        engine.estimated_tail_s()
    ));
    s.push_str(&format!("  \"mode_bank_bytes\": {mode_bank_bytes},\n"));
    s.push_str(&format!(
        "  \"dsp_state_bytes\": {},\n",
        engine.dsp_state_bytes()
    ));
    s.push_str(&format!("  \"load_time_s\": {load_time_s:.6},\n"));
    s.push_str(&format!("  \"render_time_s\": {elapsed_s:.6},\n"));
    s.push_str(&format!("  \"rtf\": {rtf:.6},\n"));
    s.push_str(&format!("  \"peak\": {:.9},\n", stats.peak));
    s.push_str(&format!("  \"rms\": {:.9},\n", stats.rms));
    s.push_str(&format!("  \"all_finite\": {},\n", stats.all_finite));
    s.push_str(&format!("  \"clipped\": {},\n", stats.clipped));
    s.push_str(&format!(
        "  \"stochastic\": {{\"enabled\": {}, \"added_excitation_energy_ratio\": {:.6}, \"direct_noise_rms_ratio\": {:.6}, \"mean_effective_mode_count\": {:.2}, \"max_givens_rel_norm_err\": {:.3e}, \"max_givens_rel_energy_err\": {:.3e}}},\n",
        sd.enabled,
        sd.added_excitation_energy_ratio,
        sd.direct_noise_rms_ratio,
        sd.mean_effective_mode_count,
        sd.max_givens_rel_norm_err,
        sd.max_givens_rel_energy_err
    ));
    s.push_str(&format!(
        "  \"sizzle\": {{\"enabled\": {}, \"sizzle_type\": \"{}\", \"sizzle_mode\": \"{}\", \"total_collisions\": {}, \"passive_damping_1_s\": {:.4}, \"re_excite_energy\": {:.6}, \"sizzle_direct_rms_ratio\": {:.6}}},\n",
        sz.enabled,
        sz.sizzle_type,
        sz.sizzle_mode,
        sz.total_collisions,
        sz.passive_damping_1_s,
        sz.re_excite_energy,
        sz.sizzle_direct_rms_ratio
    ));
    s.push_str(&format!(
        "  \"brush\": {{\"num_gestures\": {}, \"num_micro_impacts\": {}, \"direct_scrape_rms_ratio\": {:.6}}},\n",
        br.num_gestures, br.num_micro_impacts, br.direct_scrape_rms_ratio
    ));
    if let Some(sav) = engine.sav_diagnostics() {
        s.push_str(&format!(
            "  \"sav\": {{\"n_coupled\": {}, \"strain_rank\": {}, \"oversample\": {}, \"relaxation_factor\": {:.4}, \"exact_damped_prewarp\": {}, \"max_modified_energy_balance_err\": {:.3e}, \"rel_modified_energy_balance_err\": {:.3e}, \"max_aux_consistency_err_j\": {:.3e}, \"final_modified_energy_j\": {:.6e}, \"final_physical_energy_j\": {:.6e}, \"cum_work_j\": {:.6e}, \"cum_damping_j\": {:.6e}, \"peak_energy_j\": {:.6e}, \"peak_v_nl_ratio\": {:.6}, \"sav_min_arg\": {:.6}, \"sav_guard_triggered\": {}}},\n",
            sav.n_coupled,
            sav.strain_rank,
            sav.oversample,
            sav.relaxation_factor,
            sav.exact_damped_prewarp,
            sav.max_modified_energy_balance_err,
            sav.rel_modified_energy_balance_err,
            sav.max_aux_consistency_err_j,
            sav.final_modified_energy_j,
            sav.final_physical_energy_j,
            sav.cum_work_j,
            sav.cum_damping_j,
            sav.peak_energy_j,
            sav.peak_v_nl_ratio,
            sav.sav_min_arg,
            sav.sav_guard_triggered
        ));
    } else {
        s.push_str("  \"sav\": null,\n");
    }
    s.push_str("  \"stick_diagnostics\": [\n");
    let diags = engine.stick_diagnostics();
    for (i, d) in diags.iter().enumerate() {
        let comma = if i + 1 < diags.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"strike_index\": {}, \"time_s\": {:.6}, \"velocity_param\": {:.6}, \"approach_speed_m_s\": {:.6}, \"cymbal_disp_at_impact_mm\": {:.6}, \"cymbal_vel_at_impact_m_s\": {:.6}, \"contact_duration_ms\": {:.6}, \"peak_force_n\": {:.6}, \"total_impulse_ns\": {:.8}, \"num_contact_bounces\": {}, \"rebound_speed_m_s\": {:.6}, \"min_force_n\": {:.6}, \"contact_end_time_s\": {:.6}, \"stick_ke_initial_j\": {:.8}, \"stick_ke_rebound_j\": {:.8}, \"input_work_j\": {:.8}}}{}\n",
            d.strike_index,
            d.time_s,
            d.velocity_param,
            d.approach_speed_m_s,
            d.cymbal_disp_at_impact_mm,
            d.cymbal_vel_at_impact_m_s,
            d.contact_duration_ms,
            d.peak_force_n,
            d.total_impulse_ns,
            d.num_contact_bounces,
            d.rebound_speed_m_s,
            d.min_force_n,
            d.contact_end_time_s,
            d.stick_ke_initial_j,
            d.stick_ke_rebound_j,
            d.input_work_j,
            comma
        ));
    }
    s.push_str("  ]\n");
    s.push_str("}\n");
    atomic_write_text(path, &s)
}

fn cmd_prng_vectors(args: &[String]) -> Result<(), String> {
    let seed = args
        .first()
        .map(|s| parse_u64_arg(s, "seed"))
        .transpose()?
        .unwrap_or(202);
    let count = args
        .get(1)
        .map(|s| parse_u32_arg(s, "count"))
        .transpose()?
        .unwrap_or(8) as usize;

    let mut sm = SplitMix64::new(seed);
    let mut xo = Xoshiro256PlusPlus::from_seed(seed);

    println!("{{");
    print!("  \"splitmix64_u64\": [");
    for i in 0..count {
        if i > 0 {
            print!(", ");
        }
        print!("\"{:016x}\"", sm.next_u64());
    }
    println!("],");

    print!("  \"xoshiro256pp_u64\": [");
    for i in 0..count {
        if i > 0 {
            print!(", ");
        }
        print!("\"{:016x}\"", xo.next_u64());
    }
    println!("],");

    print!("  \"event_uniform_signed\": [");
    for i in 0..count {
        if i > 0 {
            print!(", ");
        }
        print!(
            "{:.17e}",
            event_uniform_signed(seed, i as u64, (i % 5 + 1) as u64)
        );
    }
    println!("]");
    println!("}}");
    Ok(())
}
