use functone_plugin_api::v2::{Event, EventType};
use functone_plugin_host::{
    validate_bundle_v2, InstrumentCreateConfigV2, InstrumentFuelPolicyV2, PluginFuelLedger,
    PluginParameterSet, PluginParameterValue, PluginRuntime,
};

const FRAMES: usize = 48_000;
const BLOCK: usize = 4096;

fn fixture_events(start: usize, end: usize) -> Vec<Event> {
    [
        (
            0,
            0,
            EventType::NoteOn,
            1_u64,
            440.0_f64.to_bits(),
            0.8_f64.to_bits(),
        ),
        (0, 1, EventType::Strike, 0, 0.8_f64.to_bits(), 0),
        (8192, 2, EventType::NoteOff, 1, 0, 0),
        (16384, 3, EventType::Strike, 0, 0.55_f64.to_bits(), 0),
        (24576, 4, EventType::Choke, 0, 0, 0),
        (32768, 5, EventType::Reset, 0, 0, 0),
    ]
    .into_iter()
    .filter(|(frame, _, _, _, _, _)| *frame >= start && *frame < end)
    .map(
        |(frame, sequence, event_type, note_id, payload0, payload1)| Event {
            sample_offset: (frame - start) as u32,
            sequence,
            event_type,
            note_id,
            payload0,
            payload1,
            payload2: 0,
        },
    )
    .collect()
}

fn write_q28(path: &str, samples: &[i32]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(path, bytes).map_err(|error| error.to_string())
}

fn run() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 4 {
        return Err(
            "usage: reference INSTRUMENT_BUNDLE RESONATOR_BUNDLE SOURCE_Q28 RESONATOR_Q28".into(),
        );
    }
    let instrument =
        validate_bundle_v2(&args[0]).map_err(|error| format!("instrument bundle: {error:?}"))?;
    let resonator =
        validate_bundle_v2(&args[1]).map_err(|error| format!("resonator bundle: {error:?}"))?;
    let runtime = PluginRuntime::new(PluginFuelLedger::default())
        .map_err(|error| format!("runtime: {error:?}"))?;
    runtime
        .validate_module_structure_v2(&instrument)
        .map_err(|error| format!("instrument module: {error:?}"))?;
    runtime
        .validate_module_structure_v2(&resonator)
        .map_err(|error| format!("resonator module: {error:?}"))?;

    let policy = InstrumentFuelPolicyV2 {
        per_call: 1_000_000_000,
        per_instrument: 1_000_000_000_000,
        per_project: 10_000_000_000_000,
    };
    let mut parameters = PluginParameterSet::new();
    parameters.insert(
        "preset".into(),
        PluginParameterValue::String("cy1_plate_128".into()),
    );
    let config = |seed, parameters| InstrumentCreateConfigV2 {
        sample_rate_hz: 48_000,
        maximum_block_frames: BLOCK as u32,
        instance_seed: seed,
        parameters,
        assets: Vec::new(),
    };
    let mut source = runtime
        .instantiate_instrument_v2(&instrument, config(42, parameters), policy)
        .map_err(|error| format!("source create: {error:?}"))?;
    let mut external = runtime
        .instantiate_audio_v2(&resonator, config(11, PluginParameterSet::new()), policy)
        .map_err(|error| format!("resonator create: {error:?}"))?;

    let mut source_pcm = Vec::with_capacity(FRAMES);
    let mut resonator_pcm = Vec::with_capacity(FRAMES);
    for start in (0..FRAMES).step_by(BLOCK) {
        let end = (start + BLOCK).min(FRAMES);
        let input = source
            .process(&fixture_events(start, end), (end - start) as u32)
            .map_err(|error| format!("source Process at {start}: {error:?}"))?;
        let output = external
            .process_with_input(Some(&input), &[], (end - start) as u32)
            .map_err(|error| format!("resonator Process at {start}: {error:?}"))?;
        source_pcm.extend(input);
        resonator_pcm.extend(output);
    }
    if source.frame_clock() != FRAMES as u64 || external.frame_clock() != FRAMES as u64 {
        return Err("direct Host frame clock mismatch".into());
    }
    write_q28(&args[2], &source_pcm)?;
    write_q28(&args[3], &resonator_pcm)?;
    external
        .destroy()
        .map_err(|error| format!("resonator destroy: {error:?}"))?;
    source
        .destroy()
        .map_err(|error| format!("source destroy: {error:?}"))?;
    println!(
        "direct_host_frames={FRAMES} block_frames={BLOCK} seed=42 source_seed=42 input_seed=11"
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
