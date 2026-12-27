use cymbalium_core::{
    ComputeBackend, CymbalEngine, CymbalEngineConfig, CymbalPreset, ExternalChannelConfig,
    QualityTier, StrikeEvent,
};
use functone_plugin_api::v2::quantize_q4_28;

const SCALE: f64 = 268_435_456.0;
const FRAMES: usize = 48_000;

#[derive(Clone, Copy)]
enum Action {
    Strike(f64),
    Choke,
    Reset,
}

fn input_fixture() -> Vec<i32> {
    let mut input = vec![0; FRAMES];
    input[2048] = (0.1 * SCALE) as i32;
    input[4096] = (0.08 * SCALE) as i32;
    input[4100] = (-0.04 * SCALE) as i32;
    for (i, sample) in input[8192..8704].iter_mut().enumerate() {
        let hash = (i as u32)
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        *sample = (((hash >> 8) as i32 & 0xffff) - 32768) << 8;
    }
    for (i, sample) in input.iter_mut().enumerate().take(24_000).skip(12_000) {
        *sample = ((0.025 * (2.0 * std::f64::consts::PI * 330.0 * i as f64 / 48_000.0).sin())
            * SCALE) as i32;
    }
    for i in (28_000..32_000).step_by(256) {
        input[i] = (0.05 * SCALE) as i32;
        input[i + 1] = (-0.025 * SCALE) as i32;
    }
    for (i, sample) in input.iter_mut().enumerate().take(41_000).skip(34_000) {
        *sample = ((0.005 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin())
            * SCALE) as i32;
    }
    input
}

fn schedule_input(engine: &mut CymbalEngine, input: &[i32]) -> Result<Vec<i32>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let raw = input
        .iter()
        .map(|&sample| f64::from(sample) / SCALE)
        .collect::<Vec<_>>();
    let config = ExternalChannelConfig {
        sample_rate: 48_000,
        radius_norm: 0.62,
        angle_rad: 0.0,
        gain: 1.0,
        start_time_s: engine.sample_clock() as f64 / 48_000.0,
        dc_remove: false,
        bandpass_hz: None,
        external_force_scale: 120.0,
    };
    engine
        .schedule_external_channel(&config, &raw)
        .map_err(|error| error.to_string())?;
    let mut output = vec![0.0; input.len()];
    engine.render_block(&mut output);
    output
        .into_iter()
        .map(|sample| quantize_q4_28(sample).map_err(|error| format!("Q4.28: {error:?}")))
        .collect()
}

fn run(block: usize) -> Result<Vec<i32>, String> {
    let preset = CymbalPreset::from_memory_embedded(
        Some(include_str!("../../../presets/cy1_plate_128.json")),
        (
            include_str!("../../../assets/modes/cy1_plate_128.cmym.json"),
            include_bytes!("../../../assets/modes/cy1_plate_128.cmym.bin").as_slice(),
        ),
        None,
        None,
    )
    .map_err(|error| error.to_string())?;
    let mut config = CymbalEngineConfig::new(48_000, QualityTier::Standard);
    config.backend = ComputeBackend::F32;
    config.enable_runtime_choke = true;
    let initial = CymbalEngine::new(&preset, config).map_err(|error| error.to_string())?;
    let mut engine = initial.clone();
    let input = input_fixture();
    let timeline = [
        (1024, 0, Action::Strike(0.5)),
        (16_384, 1, Action::Strike(0.8)),
        (25_000, 2, Action::Choke),
        (36_000, 3, Action::Reset),
    ];
    let mut output = vec![0; input.len()];
    let mut start = 0;
    while start < input.len() {
        let end = (start + block).min(input.len());
        let events = timeline
            .iter()
            .filter(|(frame, _, _)| *frame >= start && *frame < end)
            .collect::<Vec<_>>();
        let mut cursor = start;
        for (frame, _, action) in events {
            if cursor < *frame {
                let rendered = schedule_input(&mut engine, &input[cursor..*frame])?;
                output[cursor..*frame].copy_from_slice(&rendered);
            }
            match action {
                Action::Strike(velocity) => {
                    let strike = StrikeEvent::new(0.0, 0.62, 0.0, *velocity, 0.65, None)
                        .map_err(|error| error.to_string())?;
                    engine
                        .schedule_strike_at_offset(0, &strike)
                        .map_err(|error| error.to_string())?;
                }
                Action::Choke => engine
                    .trigger_choke_at_offset(0)
                    .map_err(|error| error.to_string())?,
                Action::Reset => engine.clone_from(&initial),
            }
            cursor = *frame;
        }
        if cursor < end {
            let rendered = schedule_input(&mut engine, &input[cursor..end])?;
            output[cursor..end].copy_from_slice(&rendered);
        }
        start = end;
    }
    Ok(output)
}

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("output .q28 path required")?;
    let output = run(4096)?;
    let raw = output
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect::<Vec<_>>();
    std::fs::write(path, raw).map_err(|error| error.to_string())?;
    Ok(())
}
