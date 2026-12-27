use functone_plugin_api::v2::{Event, EventType};
use functone_plugin_host::{
    validate_bundle_v2, InstrumentCreateConfigV2, InstrumentFuelPolicyV2, PluginFuelLedger,
    PluginKindV2, PluginParameterSet, PluginRuntime,
};
use std::time::Instant;

const SCALE: f64 = 268_435_456.0;
const FRAMES: usize = 48_000;

fn event(frame: usize, sequence: u32, event_type: EventType, value: f64) -> (usize, Event) {
    (
        frame,
        Event {
            sample_offset: 0,
            sequence,
            event_type,
            note_id: 0,
            payload0: value.to_bits(),
            payload1: 0,
            payload2: 0,
        },
    )
}

fn fixture() -> (Vec<i32>, Vec<(usize, Event)>) {
    let mut input = vec![0; FRAMES];
    input[2048] = (0.1 * SCALE) as i32;
    input[4096] = (0.08 * SCALE) as i32;
    input[4100] = (-0.04 * SCALE) as i32;
    for (i, sample) in input[8192..8704].iter_mut().enumerate() {
        let hash = (i as u32).wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *sample = (((hash >> 8) as i32 & 0xffff) - 32768) << 8;
    }
    for i in 12_000..24_000 {
        input[i] = ((0.025 * (2.0 * std::f64::consts::PI * 330.0 * i as f64 / 48_000.0).sin())
            * SCALE) as i32;
    }
    for i in (28_000..32_000).step_by(256) {
        input[i] = (0.05 * SCALE) as i32;
        input[i + 1] = (-0.025 * SCALE) as i32;
    }
    for i in 34_000..41_000 {
        input[i] = ((0.005 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin())
            * SCALE) as i32;
    }
    let events = vec![
        event(1024, 0, EventType::Strike, 0.5),
        event(16_384, 1, EventType::Strike, 0.8),
        event(25_000, 2, EventType::Choke, 0.0),
        event(36_000, 3, EventType::Reset, 0.0),
    ];
    (input, events)
}

fn config(seed: u64) -> InstrumentCreateConfigV2 {
    InstrumentCreateConfigV2 {
        sample_rate_hz: 48_000,
        maximum_block_frames: 4096,
        instance_seed: seed,
        parameters: PluginParameterSet::new(),
        assets: Vec::new(),
    }
}

fn fuel_policy() -> InstrumentFuelPolicyV2 {
    InstrumentFuelPolicyV2 {
        per_call: 1_000_000_000,
        per_instrument: 1_000_000_000_000,
        per_project: 10_000_000_000_000,
    }
}

fn render(
    runtime: &PluginRuntime,
    bundle: &functone_plugin_host::ValidatedBundleV2,
    input: &[i32],
    timeline: &[(usize, Event)],
    block: usize,
    seed: u64,
) -> Result<(Vec<i32>, u64, u64, u64, u64, u32, u128), String> {
    let mut instance = runtime
        .instantiate_audio_v2(
            bundle,
            config(seed),
            fuel_policy(),
        )
        .map_err(|e| format!("instantiate: {e:?}"))?;
    let started = Instant::now();
    let mut output = vec![0; input.len()];
    let mut start = 0;
    let mut max_call_fuel = 0;
    while start < input.len() {
        let end = (start + block).min(input.len());
        let mut events = timeline
            .iter()
            .filter(|(frame, _)| *frame >= start && *frame < end)
            .map(|(frame, event)| Event {
                sample_offset: (*frame - start) as u32,
                ..*event
            })
            .collect::<Vec<_>>();
        events.sort_by_key(|event| (event.sample_offset, event.sequence));
        let fuel_before = instance.fuel_usage().process_fuel;
        let rendered = instance
            .process_with_input(Some(&input[start..end]), &events, (end - start) as u32)
            .map_err(|e| format!("process at {start}: {e:?}"))?;
        if instance.frame_clock() != end as u64 {
            return Err(format!("Process Event changed absolute Host clock at frame {end}"));
        }
        let fuel_after = instance.fuel_usage().process_fuel;
        max_call_fuel = max_call_fuel.max(fuel_after.saturating_sub(fuel_before));
        output[start..end].copy_from_slice(&rendered);
        start = end;
    }
    let wall = started.elapsed().as_nanos();
    let reservation = instance.resource_usage().reserved_guest_memory_bytes;
    instance.destroy().map_err(|e| format!("destroy: {e:?}"))?;
    let usage = instance.fuel_usage();
    Ok((output, usage.create_fuel, usage.process_fuel, usage.destroy_fuel,
        max_call_fuel, reservation, wall))
}

fn write_wav(path: &str, samples: &[i32]) -> Result<(), String> {
    let mut data = Vec::with_capacity(samples.len() * 3);
    for &q28 in samples {
        let value = f64::from(q28) / SCALE;
        if value.abs() >= 1.0 {
            return Err(format!("Q4.28 output outside normalized PCM range: {value}"));
        }
        let pcm24 = (value * 8_388_607.0).round_ties_even() as i32;
        let bytes = pcm24.to_le_bytes();
        data.extend_from_slice(&bytes[..3]);
    }
    let mut wav = Vec::with_capacity(data.len() + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((data.len() + 36) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&(48_000u32 * 3).to_le_bytes());
    wav.extend_from_slice(&3u16.to_le_bytes());
    wav.extend_from_slice(&24u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    std::fs::write(path, wav).map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let bundle_path = args.next().ok_or("bundle path required")?;
    let output_path = args.next().ok_or("WAV path required")?;
    let raw_path = args.next().ok_or("raw Q4.28 path required")?;
    let bundle = validate_bundle_v2(&bundle_path).map_err(|e| format!("bundle: {e:?}"))?;
    if bundle.manifest.kind != PluginKindV2::Resonator
        || bundle.manifest.audio.inputs.len() != 1
        || bundle.manifest.audio.outputs.len() != 1
    {
        return Err("manifest is not the expected mono Resonator".into());
    }
    let ledger = PluginFuelLedger::default();
    let runtime = PluginRuntime::new(ledger.clone())
        .map_err(|e| format!("runtime: {e:?}"))?;
    runtime
        .validate_module_structure_v2(&bundle)
        .map_err(|e| format!("module: {e:?}"))?;
    let (input, timeline) = fixture();

    let (full, create_fuel, process_fuel, destroy_fuel, max_call_fuel, reserved, wall) =
        render(&runtime, &bundle, &input, &timeline, 4096, 11)?;
    if full == input {
        return Err("Guest appears to return a dry input mix".into());
    }
    let silence_input = vec![0; FRAMES];
    let (without_excitation, _, _, _, _, _, _) =
        render(&runtime, &bundle, &silence_input, &timeline, 4096, 11)?;
    if full == without_excitation {
        return Err("external input did not change the modal output".into());
    }
    let no_events = Vec::new();
    let (external_only, _, _, _, _, _, _) =
        render(&runtime, &bundle, &input, &no_events, 4096, 11)?;
    let (no_force, _, _, _, _, _, _) =
        render(&runtime, &bundle, &silence_input, &no_events, 4096, 11)?;
    if external_only.iter().all(|sample| *sample == 0)
        || no_force.iter().any(|sample| *sample != 0)
    {
        return Err("external-only and zero-input behavior did not match the physical model".into());
    }
    let (repeat, _, _, _, _, _, _) = render(&runtime, &bundle, &input, &timeline, 4096, 11)?;
    if full != repeat {
        return Err("repeat render changed Q4.28 PCM".into());
    }
    for block in [1, 64, 256, 512, 1024, 2048] {
        let (partitioned, _, _, _, _, _, _) =
            render(&runtime, &bundle, &input, &timeline, block, 11)?;
        if full != partitioned {
            return Err(format!("Q4.28 partition mismatch at block {block}"));
        }
    }

    // Independent instances share only compiled code; a silent instance stays silent.
    let (other_instance, _, _, _, _, _, _) = render(&runtime, &bundle, &input, &timeline, 4096, 12)?;
    if other_instance != full {
        return Err("seeded deterministic instance mismatch".into());
    }
    let silence = vec![0; 4096];
    let mut limited = runtime
        .instantiate_audio_v2(
            &bundle,
            config(14),
            InstrumentFuelPolicyV2 {
                per_call: 10_000_000,
                per_instrument: 1_000_000_000_000,
                per_project: 10_000_000_000_000,
            },
        )
        .map_err(|e| format!("limited-fuel create: {e:?}"))?;
    let fuel_error = limited
        .process_with_input(Some(&silence), &[], 4096)
        .expect_err("10M Fuel must be too small for a 4096-frame Plate process");
    if fuel_error.fuel_diagnostic().is_none() || !limited.is_poisoned() {
        return Err("Fuel failure did not poison the uncertain Guest state".into());
    }
    let fuel_diagnostic = fuel_error.fuel_diagnostic().expect("checked above");
    println!("expected_fuel_failure stage={} configured={} consumed={}",
             fuel_diagnostic.stage, fuel_diagnostic.configured_fuel_per_call,
             fuel_diagnostic.consumed_fuel);
    let _ = limited.destroy(); // A poisoned Instance does not invoke Guest cleanup.

    let mut isolated = runtime
        .instantiate_audio_v2(
            &bundle,
            config(13),
            fuel_policy(),
        )
        .map_err(|e| format!("isolation create: {e:?}"))?;
    let silent = isolated
        .process_with_input(Some(&silence), &[], 4096)
        .map_err(|e| format!("isolation process: {e:?}"))?;
    if silent.iter().any(|sample| *sample != 0) {
        return Err("separate silent Instance received another Instance's state".into());
    }
    isolated.destroy().map_err(|e| format!("isolation destroy: {e:?}"))?;

    let mut reset_instance = runtime
        .instantiate_audio_v2(
            &bundle,
            config(11),
            fuel_policy(),
        )
        .map_err(|e| format!("reset create: {e:?}"))?;
    let first = reset_instance
        .process_with_input(Some(&input[..4096]), &[], 4096)
        .map_err(|e| format!("reset first process: {e:?}"))?;
    reset_instance.reset().map_err(|e| format!("reset export: {e:?}"))?;
    if reset_instance.frame_clock() != 0 {
        return Err("Reset Export did not reset Host frame clock".into());
    }
    let again = reset_instance
        .process_with_input(Some(&input[..4096]), &[], 4096)
        .map_err(|e| format!("reset second process: {e:?}"))?;
    if first != again {
        return Err("Reset Export did not reproduce physical state".into());
    }
    reset_instance.destroy().map_err(|e| format!("reset destroy: {e:?}"))?;

    write_wav(&output_path, &full)?;
    let mut raw = Vec::with_capacity(full.len() * 4);
    for sample in &full {
        raw.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(&raw_path, raw).map_err(|e| e.to_string())?;
    let peak = full.iter().map(|sample| i64::from(*sample).abs()).max().unwrap_or(0) as f64 / SCALE;
    let rms = (full.iter().map(|sample| {
        let x = f64::from(*sample) / SCALE;
        x * x
    }).sum::<f64>() / full.len() as f64).sqrt();
    let tail_peak = full[41_000..].iter().map(|sample| i64::from(*sample).abs()).max().unwrap_or(0) as f64 / SCALE;
    let baseline_peak = without_excitation
        .iter()
        .map(|sample| i64::from(*sample).abs())
        .max()
        .unwrap_or(0) as f64
        / SCALE;
    let baseline_rms = (without_excitation
        .iter()
        .map(|sample| {
            let x = f64::from(*sample) / SCALE;
            x * x
        })
        .sum::<f64>()
        / without_excitation.len() as f64)
        .sqrt();
    let output_energy = full
        .iter()
        .map(|sample| {
            let x = f64::from(*sample) / SCALE;
            x * x
        })
        .sum::<f64>();
    let baseline_energy = without_excitation
        .iter()
        .map(|sample| {
            let x = f64::from(*sample) / SCALE;
            x * x
        })
        .sum::<f64>();
    let external_only_peak = external_only
        .iter()
        .map(|sample| i64::from(*sample).abs())
        .max()
        .unwrap_or(0) as f64
        / SCALE;
    let external_only_rms = (external_only
        .iter()
        .map(|sample| {
            let x = f64::from(*sample) / SCALE;
            x * x
        })
        .sum::<f64>()
        / external_only.len() as f64)
        .sqrt();
    let usage = ledger.snapshot();
    println!("frames={} peak={peak:.9} rms={rms:.9} output_energy_proxy={output_energy:.9e} strike_only_peak={baseline_peak:.9} strike_only_rms={baseline_rms:.9} strike_only_output_energy_proxy={baseline_energy:.9e} external_only_peak={external_only_peak:.9} external_only_rms={external_only_rms:.9} tail_peak={tail_peak:.9} create_fuel={} process_fuel={} destroy_fuel={} max_process_call_fuel={} reservation_bytes={} render_wall_ns={} module_compile_ns={} module_compiles={} cache_hits={} cache_misses={}",
             full.len(), create_fuel, process_fuel, destroy_fuel, max_call_fuel, reserved, wall,
             usage.module_compile_nanoseconds, usage.module_compile_count,
             usage.module_cache_hits, usage.module_cache_misses);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("CY7c.5c Host smoke failed: {error}");
        std::process::exit(1);
    }
}
