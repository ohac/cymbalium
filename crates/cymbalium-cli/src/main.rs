//! Cymbalium CLI — inspect/validate mode banks and render 48 kHz / PCM24 / Mono WAVs.
//!
//! Subcommands:
//!   cymbalium info <mode_or_preset.json>
//!   cymbalium validate <mode_or_preset.json>
//!   cymbalium render-hit --mode <path> --out <wav> [options]
//!   cymbalium render-events --mode <path> --events <events.json> --out <wav> [options]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use cymbalium_core::{
    compute_audio_stats, normalize_audio, parse_events_json, write_wav_pcm24_mono, EngineConfig,
    LinearModalEngine, ModeBank, StrikeEvent,
};

fn print_usage() {
    eprintln!(
        "Cymbalium CLI ({})\n\
         \n\
         Usage:\n\
         \x20 cymbalium info <mode_or_preset.json>\n\
         \x20 cymbalium validate <mode_or_preset.json>\n\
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
         Shared render options:\n\
         \x20 --sr <hz>                 Sample rate in Hz (default: 48000)\n\
         \x20 --block-size <n>          Internal render chunk size for verification (default: 512)\n\
         \x20 --gain <f64>              Override output gain\n\
         \x20 --contact-ms <f64>        Override base contact duration [ms]\n\
         \x20 --adapt-zones             Apply preset zone radius/hardness/bell-trim adaptation\n\
         \x20 --normalize <dBFS>        Also write a peak-normalized copy (e.g. -1.0) to <out>_norm.wav",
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
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(msg) = res {
        eprintln!("error: {msg}");
        process::exit(1);
    }
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or_else(|| "usage: cymbalium info <mode_or_preset.json>".to_string())?;
    let bank = ModeBank::load_from_path(&PathBuf::from(path)).map_err(|e| e.to_string())?;
    let sum = bank.validate().map_err(|e| e.to_string())?;
    let m = &bank.manifest;
    println!("Instrument ID     : {}", m.instrument_id);
    println!("Display Name      : {}", m.display_name);
    println!("Family            : {}", m.family);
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
        "Geometry/Material : {}, D={:.4} m, mass={:.4} kg, rho={:.1}, E={:.3e}, nu={:.3}",
        m.geometry_material.profile_type,
        m.geometry_material.diameter_m,
        m.geometry_material.shell_mass_kg,
        m.geometry_material.density_kg_m3,
        m.geometry_material.youngs_modulus_pa,
        m.geometry_material.poissons_ratio
    );
    println!(
        "Normalization     : {}, output_gain={:.4}, contact_ms={:.3}",
        m.normalization.modal_mass,
        m.normalization.output_gain,
        m.normalization.default_contact_time_ms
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
        .ok_or_else(|| "usage: cymbalium validate <mode_or_preset.json>".to_string())?;
    let bank = ModeBank::load_from_path(&PathBuf::from(path)).map_err(|e| e.to_string())?;
    let sum = bank.validate().map_err(|e| e.to_string())?;
    println!(
        "OK: {} | modes={} | f=[{:.1}, {:.1}] Hz | T60=[{:.3}, {:.3}] s | blocks={} | bytes={} | sha256_verified={}",
        sum.instrument_id,
        sum.mode_count,
        sum.min_freq_hz,
        sum.max_freq_hz,
        sum.min_t60_s,
        sum.max_t60_s,
        sum.mixing_block_count,
        sum.binary_bytes,
        sum.binary_sha256_verified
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
    s.parse::<f64>()
        .map_err(|_| format!("invalid float '{s}' for {flag}"))
}

fn parse_u32_arg(s: &str, flag: &str) -> Result<u32, String> {
    s.parse::<u32>()
        .map_err(|_| format!("invalid integer '{s}' for {flag}"))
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
    let mut gain_override: Option<f64> = None;
    let mut contact_ms_override: Option<f64> = None;
    let mut adapt_zones = false;
    let mut norm_dbfs: Option<f64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => mode_path = Some(PathBuf::from(next_val(args, &mut i, "--mode")?)),
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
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
            "--sr" => sample_rate = parse_u32_arg(next_val(args, &mut i, "--sr")?, "--sr")?,
            "--block-size" => {
                block_size =
                    parse_u32_arg(next_val(args, &mut i, "--block-size")?, "--block-size")? as usize
            }
            "--gain" => {
                gain_override = Some(parse_f64_arg(next_val(args, &mut i, "--gain")?, "--gain")?)
            }
            "--contact-ms" => {
                contact_ms_override = Some(parse_f64_arg(
                    next_val(args, &mut i, "--contact-ms")?,
                    "--contact-ms",
                )?)
            }
            "--adapt-zones" => adapt_zones = true,
            "--normalize" => {
                norm_dbfs = Some(parse_f64_arg(
                    next_val(args, &mut i, "--normalize")?,
                    "--normalize",
                )?)
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let mode_path = mode_path.ok_or_else(|| "missing required --mode <path>".to_string())?;
    let out_path = out_path.ok_or_else(|| "missing required --out <wav>".to_string())?;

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

    run_render(
        &mode_path,
        &out_path,
        &[ev],
        duration_s,
        sample_rate,
        block_size.max(1),
        gain_override,
        contact_ms_override,
        adapt_zones,
        norm_dbfs,
    )
}

fn cmd_render_events(args: &[String]) -> Result<(), String> {
    let mut mode_path: Option<PathBuf> = None;
    let mut events_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut duration_override: Option<f64> = None;
    let mut sample_rate = 48_000_u32;
    let mut block_size = 512_usize;
    let mut gain_override: Option<f64> = None;
    let mut contact_ms_override: Option<f64> = None;
    let mut adapt_zones_flag = false;
    let mut norm_dbfs: Option<f64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => mode_path = Some(PathBuf::from(next_val(args, &mut i, "--mode")?)),
            "--events" => events_path = Some(PathBuf::from(next_val(args, &mut i, "--events")?)),
            "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--duration" => {
                duration_override = Some(parse_f64_arg(
                    next_val(args, &mut i, "--duration")?,
                    "--duration",
                )?)
            }
            "--sr" => sample_rate = parse_u32_arg(next_val(args, &mut i, "--sr")?, "--sr")?,
            "--block-size" => {
                block_size =
                    parse_u32_arg(next_val(args, &mut i, "--block-size")?, "--block-size")? as usize
            }
            "--gain" => {
                gain_override = Some(parse_f64_arg(next_val(args, &mut i, "--gain")?, "--gain")?)
            }
            "--contact-ms" => {
                contact_ms_override = Some(parse_f64_arg(
                    next_val(args, &mut i, "--contact-ms")?,
                    "--contact-ms",
                )?)
            }
            "--adapt-zones" => adapt_zones_flag = true,
            "--normalize" => {
                norm_dbfs = Some(parse_f64_arg(
                    next_val(args, &mut i, "--normalize")?,
                    "--normalize",
                )?)
            }
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let mode_path = mode_path.ok_or_else(|| "missing required --mode <path>".to_string())?;
    let events_path = events_path.ok_or_else(|| "missing required --events <json>".to_string())?;
    let out_path = out_path.ok_or_else(|| "missing required --out <wav>".to_string())?;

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

    run_render(
        &mode_path,
        &out_path,
        &parsed.events,
        duration_s,
        sample_rate,
        block_size.max(1),
        gain_override,
        contact_ms_override,
        adapt_zones,
        norm_dbfs,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_render(
    mode_path: &Path,
    out_path: &Path,
    events: &[StrikeEvent],
    duration_s: f64,
    sample_rate: u32,
    block_size: usize,
    gain_override: Option<f64>,
    contact_ms_override: Option<f64>,
    adapt_zones: bool,
    norm_dbfs: Option<f64>,
) -> Result<(), String> {
    let bank = ModeBank::load_from_path(mode_path).map_err(|e| e.to_string())?;
    let cfg = EngineConfig {
        sample_rate,
        output_gain_override: gain_override,
        contact_time_ms_override: contact_ms_override,
        adapt_zones,
    };
    let mut engine = LinearModalEngine::new(bank, cfg).map_err(|e| e.to_string())?;

    let t0 = Instant::now();
    engine.schedule_strikes(events).map_err(|e| e.to_string())?;
    let n_samples = (duration_s * (sample_rate as f64)).round_ties_even() as usize;
    let mut audio = vec![0.0_f64; n_samples];
    let mut pos = 0;
    while pos < n_samples {
        let end = (pos + block_size).min(n_samples);
        engine.render_block(&mut audio[pos..end]);
        pos = end;
    }
    let elapsed_s = t0.elapsed().as_secs_f64();

    write_wav_pcm24_mono(out_path, &audio, sample_rate).map_err(|e| e.to_string())?;
    let stats = compute_audio_stats(&audio);
    let rtf = if duration_s > 0.0 {
        elapsed_s / duration_s
    } else {
        0.0
    };

    if let Some(target_db) = norm_dbfs {
        let stem = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("out");
        let norm_path = out_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .join("normalized")
            .join(format!("{stem}_norm_{target_db:.0}dBFS.wav"));
        let norm = normalize_audio(&audio, target_db);
        write_wav_pcm24_mono(&norm_path, &norm, sample_rate).map_err(|e| e.to_string())?;
    }

    println!(
        "Rendered {} | id={} | modes={} (muted={}) | sr={} Hz | dur={:.3} s | time={:.4} s | RTF={:.4}x | peak={:.2} dBFS | rms={:.2} dBFS | clipped={}",
        out_path.display(),
        engine.bank().manifest.instrument_id,
        engine.active_mode_count(),
        engine.muted_above_nyquist(),
        sample_rate,
        duration_s,
        elapsed_s,
        rtf,
        stats.peak_dbfs,
        stats.rms_dbfs,
        stats.clipped
    );
    Ok(())
}
