//! ABI v2 Resonator Guest mapping Q4.28 input samples to a physical modal force.
use super::*;
use cymbalium_core::{
    ComputeBackend, CymbalEngine, CymbalEngineConfig, CymbalPreset, ExternalChannelConfig,
    QualityTier, StrikeEvent,
};

/// One unit of the decoded Q4.28 input (the numeric value 1.0) is mapped to
/// one Newton of generalized external force before the mode-shape projection.
const NEWTONS_PER_INPUT_UNIT: f64 = 120.0;
const FORCE_RADIUS_NORM: f64 = 0.62;
const FORCE_ANGLE_RAD: f64 = 0.0;
const Q4_28_SCALE: f64 = 268_435_456.0;

pub(super) struct Resonator {
    initial: Box<CymbalEngine>,
    engine: Box<CymbalEngine>,
    active: BTreeSet<u64>,
    next: u64,
    maximum: u32,
}

impl Resonator {
    pub(super) fn create(r: CreateRequest, params: &[OwnedParameter]) -> Result<Self, Status> {
        r.validate().map_err(|_| Status::InvalidRequest)?;
        if r.channel_count != 1 || r.asset_count != 0 || !params.is_empty() {
            return Err(Status::Unsupported);
        }
        let preset = CymbalPreset::from_memory_embedded(
            Some(include_str!("../../../presets/cy1_plate_128.json")),
            (
                include_str!("../../../assets/modes/cy1_plate_128.cmym.json"),
                include_bytes!("../../../assets/modes/cy1_plate_128.cmym.bin").as_slice(),
            ),
            None,
            None,
        )
        .map_err(|_| Status::PluginError)?;
        let mut config = CymbalEngineConfig::new(r.sample_rate_hz, QualityTier::Standard);
        config.backend = ComputeBackend::F32;
        config.enable_runtime_choke = true;
        let engine = Box::new(CymbalEngine::new(&preset, config).map_err(|_| Status::Unsupported)?);
        Ok(Self {
            initial: engine.clone(),
            engine,
            active: BTreeSet::new(),
            next: 0,
            maximum: r.maximum_block_frames,
        })
    }

    pub(super) fn reset(&mut self) {
        self.engine.clone_from(&self.initial);
        self.active.clear();
        self.next = 0;
    }

    fn reset_at_event(&mut self) {
        self.engine.clone_from(&self.initial);
        self.active.clear();
    }

    fn apply(&mut self, event: &Event) -> Result<(), Status> {
        match event.event_type {
            EventType::NoteOn if event.note_id != 0 && self.active.insert(event.note_id) => Ok(()),
            EventType::NoteOff if event.note_id != 0 && self.active.remove(&event.note_id) => {
                Ok(())
            }
            EventType::AllNotesOff if event.note_id == 0 => {
                self.active.clear();
                Ok(())
            }
            EventType::Reset if event.note_id == 0 => {
                self.reset_at_event();
                Ok(())
            }
            EventType::Choke if event.note_id == 0 && event.payload0 == 0 => self
                .engine
                .trigger_choke_at_offset(0)
                .map_err(|_| Status::PluginError),
            EventType::Strike
                if event.payload1 == 0
                    && event.payload2 == 0
                    && (event.note_id == 0 || self.active.contains(&event.note_id)) =>
            {
                let strike = StrikeEvent::new(
                    0.0,
                    FORCE_RADIUS_NORM,
                    FORCE_ANGLE_RAD,
                    f64::from_bits(event.payload0),
                    0.65,
                    None,
                )
                .map_err(|_| Status::InvalidBuffer)?;
                self.engine
                    .schedule_strike_at_offset(0, &strike)
                    .map_err(|_| Status::PluginError)
            }
            _ => Err(Status::InvalidBuffer),
        }
    }

    fn render_input(&mut self, input: &[i32], output: &mut [i32]) -> Result<(), Status> {
        if input.len() != output.len() {
            return Err(Status::InvalidBuffer);
        }
        if input.is_empty() {
            return Ok(());
        }
        let start_sample = self.engine.sample_clock();
        let raw = input
            .iter()
            .map(|&sample| f64::from(sample) / Q4_28_SCALE)
            .collect::<Vec<_>>();
        let excitation = ExternalChannelConfig {
            sample_rate: self.engine.sample_rate(),
            radius_norm: FORCE_RADIUS_NORM,
            angle_rad: FORCE_ANGLE_RAD,
            gain: 1.0,
            start_time_s: start_sample as f64 / f64::from(self.engine.sample_rate()),
            dc_remove: false,
            bandpass_hz: None,
            external_force_scale: NEWTONS_PER_INPUT_UNIT,
        };
        self.engine
            .schedule_external_channel(&excitation, &raw)
            .map_err(|_| Status::PluginError)?;
        let mut rendered = vec![0.0; input.len()];
        self.engine.render_block(&mut rendered);
        for (dst, sample) in output.iter_mut().zip(rendered) {
            let scaled = sample * Q4_28_SCALE;
            if !scaled.is_finite() || scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
                return Err(Status::PluginError);
            }
            *dst = v2::quantize_q4_28(sample).map_err(|_| Status::PluginError)?;
        }
        Ok(())
    }

    pub(super) fn process_audio(
        &mut self,
        start: u64,
        events: &[Event],
        input: &[i32],
        output: &mut [i32],
    ) -> Result<(), Status> {
        if start != self.next
            || input.is_empty()
            || input.len() != output.len()
            || input.len() > self.maximum as usize
        {
            return Err(Status::InvalidRequest);
        }
        let end = start
            .checked_add(input.len() as u64)
            .ok_or(Status::InvalidRequest)?;
        v2::validate_event_batch(events, input.len() as u32).map_err(|_| Status::InvalidBuffer)?;
        let mut cursor = 0usize;
        for event in events {
            let at = event.sample_offset as usize;
            if cursor < at {
                self.render_input(&input[cursor..at], &mut output[cursor..at])?;
            }
            self.apply(event)?;
            cursor = at;
        }
        self.render_input(&input[cursor..], &mut output[cursor..])?;
        self.next = end;
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    fn request() -> CreateRequest {
        CreateRequest {
            sample_rate_hz: 48_000,
            maximum_block_frames: 4096,
            channel_count: 1,
            channel_layout: 1,
            instance_seed: 42,
            parameter_table_ptr: 0,
            parameter_count: 0,
            asset_table_ptr: 0,
            asset_count: 0,
        }
    }

    fn event(at: u32, sequence: u32, event_type: EventType, value: f64) -> Event {
        Event {
            sample_offset: at,
            sequence,
            event_type,
            note_id: 0,
            payload0: value.to_bits(),
            payload1: 0,
            payload2: 0,
        }
    }

    fn fixture() -> (Vec<i32>, Vec<(usize, Event)>) {
        let frames = 10_241;
        let mut input = vec![0; frames];
        for (i, sample) in input[..128].iter_mut().enumerate() {
            // A deterministic short noise burst, kept well below full scale.
            let hash = (i as u32)
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            *sample = (((hash >> 8) as i32 & 0xffff) - 32768) << 11;
        }
        for (i, sample) in input.iter_mut().enumerate() {
            let periodic = if (128..2048).contains(&i) {
                ((i as f64 * 2.0 * std::f64::consts::PI * 440.0 / 48_000.0).sin()
                    * 0.03
                    * Q4_28_SCALE) as i32
            } else {
                0
            };
            *sample = sample.saturating_add(periodic);
        }
        input[4096] = (0.2 * Q4_28_SCALE) as i32;
        input[4097] = (-0.1 * Q4_28_SCALE) as i32;
        let events = vec![
            (1536, event(0, 0, EventType::Strike, 0.65)),
            (6144, event(0, 1, EventType::Choke, 0.0)),
            (8192, event(0, 2, EventType::Reset, 0.0)),
            (8192, event(0, 3, EventType::Strike, 0.4)),
        ];
        (input, events)
    }

    fn render_partition(block: usize, input: &[i32], timeline: &[(usize, Event)]) -> Vec<i32> {
        let mut instance = Resonator::create(request(), &[]).unwrap();
        let mut result = vec![0; input.len()];
        let mut start = 0;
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
            instance
                .process_audio(
                    start as u64,
                    &events,
                    &input[start..end],
                    &mut result[start..end],
                )
                .unwrap();
            start = end;
        }
        result
    }

    #[test]
    fn physical_input_is_not_dry_mix_and_tail_persists_after_input_stops() {
        let mut instance = Resonator::create(request(), &[]).unwrap();
        let silence = vec![0; 4096];
        let mut out = vec![0; silence.len()];
        instance.process_audio(0, &[], &silence, &mut out).unwrap();
        assert!(out.iter().all(|sample| *sample == 0));

        let mut impulse = vec![0; 4096];
        impulse[0] = (0.1 * Q4_28_SCALE) as i32;
        instance
            .process_audio(4096, &[], &impulse, &mut out)
            .unwrap();
        assert!(out.iter().any(|sample| *sample != 0));
        assert_ne!(out[0], impulse[0], "input was passed through as a dry mix");
        assert!(out[128..].iter().any(|sample| *sample != 0));
        let peak = out.iter().map(|x| i64::from(*x).abs()).max().unwrap_or(0) as f64 / Q4_28_SCALE;
        assert!(
            peak < 1.0,
            "test input unexpectedly approached Q4.28 clipping"
        );

        let mut tail = vec![0; 4096];
        instance
            .process_audio(8192, &[], &silence, &mut tail)
            .unwrap();
        assert!(tail[..512].iter().any(|sample| *sample != 0));
    }

    #[test]
    fn reset_export_reproduces_output_and_all_partitions_are_identical() {
        let (input, events) = fixture();
        let expected = render_partition(4096, &input, &events);
        for block in [1, 64, 256, 512, 1024, 2048, 4096] {
            assert_eq!(
                render_partition(block, &input, &events),
                expected,
                "block {block}"
            );
        }

        let mut instance = Resonator::create(request(), &[]).unwrap();
        let mut first = vec![0; 512];
        let mut second = vec![0; 512];
        let mut silence = vec![0; 512];
        silence[0] = (0.1 * Q4_28_SCALE) as i32;
        instance
            .process_audio(0, &[], &silence, &mut first)
            .unwrap();
        instance.reset();
        instance
            .process_audio(0, &[], &silence, &mut second)
            .unwrap();
        assert_eq!(first, second);
    }
}
