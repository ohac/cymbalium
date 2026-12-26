//! Cymbalium CLI — inspect/validate presets & mode banks and render 48 kHz / PCM24 / Mono WAVs.
//!
//! Subcommands:
//!   cymbalium info <preset_or_mode.json> [--quality <tier>] [--stochastic <preset|json>]
//!   cymbalium validate <preset_or_mode.json>
//!   cymbalium render-hit --mode <path> --out <wav> [options]
//!   cymbalium render-events --mode <path> --events <events.json> --out <wav> [options]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use cymbalium_core::json::parse_json;
use cymbalium_core::{
    compute_audio_stats, event_uniform_signed, normalize_audio, parse_events_json,
    reject_unsupported_feature, write_wav_pcm24_mono, CymbalEngine, CymbalEngineConfig,
    CymbalPreset, QualityTier, SplitMix64, StochasticConfig, StrikeEvent, StrikeModel,
    Xoshiro256PlusPlus,
};

fn print_usage() {
    eprintln!(
        "Cymbalium CLI ({})\n\
         \n\
         Usage:\n\
         \x20 cymbalium info <preset_or_mode.json> [--quality <tier>] [--stochastic <preset|json>]\n\
         \x20 cymbalium validate <preset_or_mode.json>\n\
         \x20 cymbalium render-hit --mode <path> --out <out.wav> [options]\n\
         \x20 cymbalium render-events --mode <path> --events <events.json> --out <out.wav> [options]\n\
         \n\
         Options (render-hit):\n\
         \x20 --zone <bell|bow|edge>    Strike zone (default: bow)\n\
         \x20 --r <0..1>                Normalized strike radius (overrides --zone radius)\n\
         \x20 --theta <rad>             Strike angle in radians (default: 0.0)\n\
         \x20 --velocity <0..1>         Strike velocity (default: 0.75)\n\
         \x20 --hardness <0..1>         Stick hardness (default: 0.65)\n\
         \x20 --time <sec>              Strike onset time in seconds (default: 0.02)\n\
         \x20 --duration <sec>          Output duration in seconds (default: 3.5)\n\
         \n\
         CY6b Engine & Stochastic Options:\n\
         \x20 --preset <path>           Alias for --mode <path>\n\
         \x20 --quality <tier>          Compute quality: light (default), minimal-hertz, standard\n\
         \x20                           (Note: 'full' nonlinear SAV is CY6c and explicitly rejected)\n\
         \x20 --strike-model <model>    unidirectional | hertz (defaults from --quality)\n\
         \x20 --stochastic <spec>       Preset name (off, mild, medium, strong, drift-only,\n\
         \x20                           givens-only, crash-thin, crash-medium) or path to JSON file\n\
         \x20 --seed <u64>              Set all three seeds deterministically from a base seed\n\
         \x20 --instrument-seed <u64>   Override instrument_seed (OU modal drift)\n\
         \x20 --performance-seed <u64>  Override performance_seed (strike micro-variation)\n\
         \x20 --noise-seed <u64>        Override noise_seed (noise excitation, Givens, shimmer)\n\
         \x20 --choke <sec>             Optional hand choke onset time [s]\n\
         \n\
         Shared Render Options:\n\
         \x20 --sr <hz>                 Sample rate in Hz (default: 48000)\n\
         \x20 --block-size <n>          Internal render chunk size (default: 512)\n\
         \x20 --gain <f64>              Override output gain\n\
         \x20 --contact-ms <f64>        Override unidirectional base contact duration [ms]\n\
         \x20 --adapt-zones             Apply preset zone radius/hardness/bell-trim adaptation\n\
         \x20 --normalize <dBFS>        Also write a peak-normalized copy (e.g. -1.0)\n\
         \x20 --dump-diagnostics <json> Write Hertz contact & stochastic diagnostics to JSON",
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

fn cmd_info(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or_else(|| {
        "usage: cymbalium info <preset_or_mode.json> [--quality <tier>] [--stochastic <spec>]"
            .to_string()
    })?;

    let mut quality = QualityTier::Standard;
    let mut stoch = StochasticConfig::off();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--quality" => {
                quality = QualityTier::parse(next_val(args, &mut i, "--quality")?)
                    .map_err(|e| e.to_string())?;
            }
            "--stochastic" => {
                stoch = load_stochastic_spec(next_val(args, &mut i, "--stochastic")?)?;
            }
            other => return Err(format!("unknown option '{other}' for info")),
        }
        i += 1;
    }

    let preset = CymbalPreset::load_from_path(&PathBuf::from(path)).map_err(|e| e.to_string())?;
    let bank = preset.bank_for_quality(quality);
    let sum = bank.validate().map_err(|e| e.to_string())?;
    let m = &bank.manifest;
    println!("Preset ID         : {}", preset.preset_id);
    println!("Instrument ID     : {}", m.instrument_id);
    println!("Display Name      : {}", preset.display_name);
    println!("Family            : {}", preset.family);
    println!("Format Version    : {}", m.format_version);
    println!("Generator Version : {}", m.generator_version);
    println!("Source Hash       : {}", m.source_artifact_hash);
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
            "available (unhammered axisymmetric shell bank)"
        } else {
            "shared with active bank (no separate hammering blocks)"
        }
    );
    println!(
        "Geometry/Material : {}, D={:.4} m, mass={:.4} kg, rho={:.1}, E={:.3e}, nu={:.3}",
        m.geometry_material.profile_type,
        m.geometry_material.diameter_m,
        m.geometry_material.shell_mass_kg,
        m.geometry_material.density_kg_m3,
        m.geometry_material.youngs_modulus_pa,
        m.geometry_material.poissons_ratio
    );
    println!(
        "Normalization     : {}, output_gain={:.4}, contact_ms={:.3}, ref_imp={:.4}",
        m.normalization.modal_mass,
        m.normalization.output_gain,
        m.normalization.default_contact_time_ms,
        m.normalization.reference_impulse_scale
    );
    println!(
        "Hertz Stick       : mass={:.4} kg, K_base={:.2e}, e={:.2}, v_max={:.2} m/s, exp={:.2}, substeps={}",
        preset.hertz_stick.stick_mass_kg,
        preset.hertz_stick.contact_stiffness_base,
        preset.hertz_stick.restitution_coeff,
        preset.hertz_stick.max_impact_velocity_m_s,
        preset.hertz_stick.velocity_exponent,
        preset.hertz_stick.substeps
    );
    println!(
        "Active Config     : quality={}, strike_model={}, stochastic_enabled={}",
        quality.as_str(),
        quality.default_strike_model().as_str(),
        stoch.enabled
    );
    if stoch.enabled {
        println!(
            "Stochastic Detail : rand={:.2}, A_noise={:.2} ({}/{}), B_var={:.2}, C_drift={:.2} (shared={:.2}), D_givens={:.2} ({}), E_shim={:.2}, wash={:.2}, seeds=({},{},{})",
            stoch.randomness,
            stoch.excitation_noise,
            stoch.noise_color.as_str(),
            stoch.noise_drive_mode.as_str(),
            stoch.strike_variation,
            stoch.modal_drift,
            stoch.drift_shared_fraction,
            stoch.modal_diffusion,
            stoch.givens_mode.as_str(),
            stoch.shimmer,
            stoch.wash,
            stoch.instrument_seed,
            stoch.performance_seed,
            stoch.noise_seed
        );
    }
    println!(
        "Implemented (CY6b): light, minimal-hertz, standard, unidirectional, hertz, stochastic A-E, independent OU, Givens, choke"
    );
    println!(
        "Deferred (CY6c)   : full (nonlinear SAV), hihat, sizzle, brush, mallet, external-audio"
    );
    println!(
        "Provenance        : phase={}, model={}, calibration={}, license={}",
        m.provenance.origin_phase,
        m.provenance.physical_model,
        m.provenance.calibration_basis,
        m.provenance.license_status
    );
    println!(
        "Binary Payload    : {} ({} bytes, sha256={}...)",
        m.binary_file,
        sum.binary_bytes,
        &m.binary_sha256[..16]
    );
    Ok(())
}

fn cmd_validate(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or_else(|| "usage: cymbalium validate <preset_or_mode.json>".to_string())?;
    let preset = CymbalPreset::load_from_path(&PathBuf::from(path)).map_err(|e| e.to_string())?;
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
    println!(
        "OK: {} | modes={} | f=[{:.1}, {:.1}] Hz | T60=[{:.3}, {:.3}] s | blocks={} | bytes={} | sha256_verified={}{}",
        sum.instrument_id,
        sum.mode_count,
        sum.min_freq_hz,
        sum.max_freq_hz,
        sum.min_t60_s,
        sum.max_t60_s,
        sum.mixing_block_count,
        sum.binary_bytes,
        sum.binary_sha256_verified,
        base_note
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

struct RenderCommonOpts {
    mode_path: PathBuf,
    out_path: PathBuf,
    sample_rate: u32,
    block_size: usize,
    quality: QualityTier,
    strike_model: Option<StrikeModel>,
    stochastic: StochasticConfig,
    gain_override: Option<f64>,
    contact_ms_override: Option<f64>,
    adapt_zones: bool,
    choke_time_s: Option<f64>,
    norm_dbfs: Option<f64>,
    diag_out: Option<PathBuf>,
}

#[allow(clippy::too_many_arguments)]
fn parse_shared_flag(
    args: &[String],
    i: &mut usize,
    mode_path: &mut Option<PathBuf>,
    out_path: &mut Option<PathBuf>,
    sample_rate: &mut u32,
    block_size: &mut usize,
    quality: &mut QualityTier,
    strike_model: &mut Option<StrikeModel>,
    stochastic: &mut StochasticConfig,
    base_seed: &mut Option<u64>,
    inst_seed: &mut Option<u64>,
    perf_seed: &mut Option<u64>,
    noise_seed: &mut Option<u64>,
    gain_override: &mut Option<f64>,
    contact_ms_override: &mut Option<f64>,
    adapt_zones: &mut bool,
    choke_time_s: &mut Option<f64>,
    norm_dbfs: &mut Option<f64>,
    diag_out: &mut Option<PathBuf>,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--mode" | "--preset" => {
            *mode_path = Some(PathBuf::from(next_val(args, i, &args[*i])?));
            Ok(true)
        }
        "--out" => {
            *out_path = Some(PathBuf::from(next_val(args, i, "--out")?));
            Ok(true)
        }
        "--sr" => {
            *sample_rate = parse_u32_arg(next_val(args, i, "--sr")?, "--sr")?;
            Ok(true)
        }
        "--block-size" => {
            let b = parse_u32_arg(next_val(args, i, "--block-size")?, "--block-size")? as usize;
            if b == 0 {
                return Err("--block-size must be >= 1".into());
            }
            *block_size = b;
            Ok(true)
        }
        "--quality" => {
            *quality =
                QualityTier::parse(next_val(args, i, "--quality")?).map_err(|e| e.to_string())?;
            Ok(true)
        }
        "--strike-model" => {
            *strike_model = Some(
                StrikeModel::parse(next_val(args, i, "--strike-model")?)
                    .map_err(|e| e.to_string())?,
            );
            Ok(true)
        }
        "--stochastic" => {
            *stochastic = load_stochastic_spec(next_val(args, i, "--stochastic")?)?;
            Ok(true)
        }
        "--seed" => {
            *base_seed = Some(parse_u64_arg(next_val(args, i, "--seed")?, "--seed")?);
            Ok(true)
        }
        "--instrument-seed" => {
            *inst_seed = Some(parse_u64_arg(
                next_val(args, i, "--instrument-seed")?,
                "--instrument-seed",
            )?);
            Ok(true)
        }
        "--performance-seed" => {
            *perf_seed = Some(parse_u64_arg(
                next_val(args, i, "--performance-seed")?,
                "--performance-seed",
            )?);
            Ok(true)
        }
        "--noise-seed" => {
            *noise_seed = Some(parse_u64_arg(
                next_val(args, i, "--noise-seed")?,
                "--noise-seed",
            )?);
            Ok(true)
        }
        "--gain" => {
            *gain_override = Some(parse_f64_arg(next_val(args, i, "--gain")?, "--gain")?);
            Ok(true)
        }
        "--contact-ms" => {
            *contact_ms_override = Some(parse_f64_arg(
                next_val(args, i, "--contact-ms")?,
                "--contact-ms",
            )?);
            Ok(true)
        }
        "--adapt-zones" => {
            *adapt_zones = true;
            Ok(true)
        }
        "--choke" => {
            *choke_time_s = Some(parse_f64_arg(next_val(args, i, "--choke")?, "--choke")?);
            Ok(true)
        }
        "--normalize" => {
            *norm_dbfs = Some(parse_f64_arg(
                next_val(args, i, "--normalize")?,
                "--normalize",
            )?);
            Ok(true)
        }
        "--dump-diagnostics" => {
            *diag_out = Some(PathBuf::from(next_val(args, i, "--dump-diagnostics")?));
            Ok(true)
        }
        "--sizzle" | "--brush" | "--mallet" | "--external" | "--hihat" | "--nonlinear" => {
            let feat = args[*i].trim_start_matches("--");
            reject_unsupported_feature(feat).map_err(|e| e.to_string())?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn apply_seed_overrides(
    stoch: &mut StochasticConfig,
    base_seed: Option<u64>,
    inst_seed: Option<u64>,
    perf_seed: Option<u64>,
    noise_seed: Option<u64>,
) {
    if let Some(b) = base_seed {
        stoch.instrument_seed = b.wrapping_add(101);
        stoch.performance_seed = b.wrapping_add(202);
        stoch.noise_seed = b.wrapping_add(303);
    }
    if let Some(s) = inst_seed {
        stoch.instrument_seed = s;
    }
    if let Some(s) = perf_seed {
        stoch.performance_seed = s;
    }
    if let Some(s) = noise_seed {
        stoch.noise_seed = s;
    }
}

fn cmd_render_hit(args: &[String]) -> Result<(), String> {
    let mut mode_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut zone: Option<String> = Some("bow".into());
    let mut r_override: Option<f64> = None;
    let mut theta = 0.0_f64;
    let mut velocity = 0.75_f64;
    let mut hardness = 0.65_f64;
    let mut time_s = 0.02_f64;
    let mut duration_s = 3.5_f64;
    let mut sample_rate = 48_000_u32;
    let mut block_size = 512_usize;
    let mut quality = QualityTier::Light;
    let mut strike_model: Option<StrikeModel> = None;
    let mut stochastic = StochasticConfig::off();
    let mut base_seed: Option<u64> = None;
    let mut inst_seed: Option<u64> = None;
    let mut perf_seed: Option<u64> = None;
    let mut noise_seed: Option<u64> = None;
    let mut gain_override: Option<f64> = None;
    let mut contact_ms_override: Option<f64> = None;
    let mut adapt_zones = false;
    let mut choke_time_s: Option<f64> = None;
    let mut norm_dbfs: Option<f64> = None;
    let mut diag_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        if parse_shared_flag(
            args,
            &mut i,
            &mut mode_path,
            &mut out_path,
            &mut sample_rate,
            &mut block_size,
            &mut quality,
            &mut strike_model,
            &mut stochastic,
            &mut base_seed,
            &mut inst_seed,
            &mut perf_seed,
            &mut noise_seed,
            &mut gain_override,
            &mut contact_ms_override,
            &mut adapt_zones,
            &mut choke_time_s,
            &mut norm_dbfs,
            &mut diag_out,
        )? {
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

    apply_seed_overrides(&mut stochastic, base_seed, inst_seed, perf_seed, noise_seed);

    let opts = RenderCommonOpts {
        mode_path: mode_path.ok_or_else(|| "missing required --mode <path>".to_string())?,
        out_path: out_path.ok_or_else(|| "missing required --out <wav>".to_string())?,
        sample_rate,
        block_size,
        quality,
        strike_model,
        stochastic,
        gain_override,
        contact_ms_override,
        adapt_zones,
        choke_time_s,
        norm_dbfs,
        diag_out,
    };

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

    run_render(&opts, &[ev], duration_s)
}

fn cmd_render_events(args: &[String]) -> Result<(), String> {
    let mut mode_path: Option<PathBuf> = None;
    let mut events_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut duration_override: Option<f64> = None;
    let mut sample_rate = 48_000_u32;
    let mut block_size = 512_usize;
    let mut quality = QualityTier::Light;
    let mut strike_model: Option<StrikeModel> = None;
    let mut stochastic = StochasticConfig::off();
    let mut base_seed: Option<u64> = None;
    let mut inst_seed: Option<u64> = None;
    let mut perf_seed: Option<u64> = None;
    let mut noise_seed: Option<u64> = None;
    let mut gain_override: Option<f64> = None;
    let mut contact_ms_override: Option<f64> = None;
    let mut adapt_zones_flag = false;
    let mut choke_time_s: Option<f64> = None;
    let mut norm_dbfs: Option<f64> = None;
    let mut diag_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        if parse_shared_flag(
            args,
            &mut i,
            &mut mode_path,
            &mut out_path,
            &mut sample_rate,
            &mut block_size,
            &mut quality,
            &mut strike_model,
            &mut stochastic,
            &mut base_seed,
            &mut inst_seed,
            &mut perf_seed,
            &mut noise_seed,
            &mut gain_override,
            &mut contact_ms_override,
            &mut adapt_zones_flag,
            &mut choke_time_s,
            &mut norm_dbfs,
            &mut diag_out,
        )? {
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
    let ev_text = fs::read_to_string(&events_path).map_err(|e| e.to_string())?;
    let parsed = parse_events_json(&ev_text).map_err(|e| e.to_string())?;
    let last_t = parsed
        .events
        .iter()
        .map(|e| e.time_s)
        .fold(0.0_f64, f64::max);
    let duration_s = duration_override
        .or(parsed.duration_s)
        .unwrap_or(last_t + 3.5);
    let adapt_zones = adapt_zones_flag || parsed.adapt_zones;

    apply_seed_overrides(&mut stochastic, base_seed, inst_seed, perf_seed, noise_seed);

    let opts = RenderCommonOpts {
        mode_path: mode_path.ok_or_else(|| "missing required --mode <path>".to_string())?,
        out_path: out_path.ok_or_else(|| "missing required --out <wav>".to_string())?,
        sample_rate,
        block_size,
        quality,
        strike_model,
        stochastic,
        gain_override,
        contact_ms_override,
        adapt_zones,
        choke_time_s,
        norm_dbfs,
        diag_out,
    };

    run_render(&opts, &parsed.events, duration_s)
}

fn run_render(
    opts: &RenderCommonOpts,
    events: &[StrikeEvent],
    duration_s: f64,
) -> Result<(), String> {
    let preset = CymbalPreset::load_from_path(&opts.mode_path).map_err(|e| e.to_string())?;
    let mut cfg = CymbalEngineConfig::new(opts.sample_rate, opts.quality);
    cfg.strike_model = opts.strike_model;
    cfg.stochastic = opts.stochastic.clone();
    cfg.output_gain_override = opts.gain_override;
    cfg.contact_time_ms_override = opts.contact_ms_override;
    cfg.adapt_zones = opts.adapt_zones;
    cfg.choke_time_s = opts.choke_time_s;

    let mut engine = CymbalEngine::new(&preset, cfg).map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    engine.schedule_strikes(events).map_err(|e| e.to_string())?;
    let n_samples = (duration_s * (opts.sample_rate as f64)).round_ties_even() as usize;
    let mut audio = vec![0.0_f64; n_samples];
    let mut pos = 0;
    while pos < n_samples {
        let end = (pos + opts.block_size).min(n_samples);
        engine.render_block(&mut audio[pos..end]);
        pos = end;
    }
    let elapsed_s = t0.elapsed().as_secs_f64();

    write_wav_pcm24_mono(&opts.out_path, &audio, opts.sample_rate).map_err(|e| e.to_string())?;
    let stats = compute_audio_stats(&audio);
    let rtf = if duration_s > 0.0 {
        elapsed_s / duration_s
    } else {
        0.0
    };

    if let Some(target_db) = opts.norm_dbfs {
        let stem = opts
            .out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("out");
        let norm_path = opts
            .out_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("normalized")
            .join(format!("{stem}_norm_{target_db:.0}dBFS.wav"));
        let norm = normalize_audio(&audio, target_db);
        write_wav_pcm24_mono(&norm_path, &norm, opts.sample_rate).map_err(|e| e.to_string())?;
    }

    if let Some(diag_path) = &opts.diag_out {
        write_diagnostics_json(diag_path, &engine, elapsed_s, rtf, &stats)?;
    }

    println!(
        "Rendered {} | id={} | quality={} | strike={} | stoch={} | modes={} (muted={}) | sr={} Hz | dur={:.3} s | time={:.4} s | RTF={:.4}x | peak={:.2} dBFS | rms={:.2} dBFS | clipped={}",
        opts.out_path.display(),
        engine.bank().manifest.instrument_id,
        engine.quality().as_str(),
        engine.strike_model().as_str(),
        if opts.stochastic.enabled { "on" } else { "off" },
        engine.active_mode_count(),
        engine.muted_above_nyquist(),
        opts.sample_rate,
        duration_s,
        elapsed_s,
        rtf,
        stats.peak_dbfs,
        stats.rms_dbfs,
        stats.clipped
    );
    Ok(())
}

fn write_diagnostics_json(
    path: &Path,
    engine: &CymbalEngine,
    elapsed_s: f64,
    rtf: f64,
    stats: &cymbalium_core::AudioStats,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let sd = engine.stochastic_diagnostics();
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
        "  \"strike_model\": \"{}\",\n",
        engine.strike_model().as_str()
    ));
    s.push_str(&format!("  \"render_time_s\": {:.6},\n", elapsed_s));
    s.push_str(&format!("  \"rtf\": {:.6},\n", rtf));
    s.push_str(&format!("  \"peak\": {:.9},\n", stats.peak));
    s.push_str(&format!("  \"rms\": {:.9},\n", stats.rms));
    s.push_str(&format!("  \"all_finite\": {},\n", stats.all_finite));
    s.push_str(&format!("  \"clipped\": {},\n", stats.clipped));
    s.push_str("  \"stochastic\": {\n");
    s.push_str(&format!("    \"enabled\": {},\n", sd.enabled));
    s.push_str(&format!(
        "    \"added_excitation_energy_ratio\": {:.6},\n",
        sd.added_excitation_energy_ratio
    ));
    s.push_str(&format!(
        "    \"direct_noise_rms_ratio\": {:.6},\n",
        sd.direct_noise_rms_ratio
    ));
    s.push_str(&format!(
        "    \"mean_effective_mode_count\": {:.2},\n",
        sd.mean_effective_mode_count
    ));
    s.push_str(&format!(
        "    \"max_givens_rel_norm_err\": {:.3e},\n",
        sd.max_givens_rel_norm_err
    ));
    s.push_str(&format!(
        "    \"max_givens_rel_energy_err\": {:.3e}\n",
        sd.max_givens_rel_energy_err
    ));
    s.push_str("  },\n");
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

    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, s).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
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
