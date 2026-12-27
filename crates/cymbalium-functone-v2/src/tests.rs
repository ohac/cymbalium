use super::*;
use cymbalium_functone::{
    abi::{Param, ParamValue, VoiceContextV1},
    PluginState,
};
use EventType::*;

const PRESETS: [&str; 2] = ["cy1_plate_128", "cy4_natural_ride"];

pub(crate) fn request() -> CreateRequest {
    CreateRequest {
        sample_rate_hz: 48000,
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
fn instrument(id: &str, amount: f64, seed: u64) -> Instrument {
    let mut r = request();
    r.instance_seed = seed;
    Instrument::create(
        r,
        &[
            OwnedParameter {
                id: "preset".into(),
                value: Value::String(id.into()),
            },
            OwnedParameter {
                id: "stochastic_amount".into(),
                value: Value::F64(amount),
            },
        ],
    )
    .unwrap()
}
fn event(at: u32, seq: u32, ty: EventType) -> Event {
    Event {
        sample_offset: at,
        sequence: seq,
        event_type: ty,
        note_id: u64::from(matches!(ty, NoteOn | NoteOff)),
        payload0: if ty == NoteOn { 440f64.to_bits() } else { 0 },
        payload1: 0,
        payload2: 0,
    }
}
fn hit(at: u32, seq: u32, v: f64) -> Event {
    Event {
        payload0: v.to_bits(),
        ..event(at, seq, Strike)
    }
}

fn render(inst: &mut Instrument, timeline: &[Event], len: usize, block: usize) -> Vec<i32> {
    let mut samples = vec![0.; len];
    for (index, chunk) in samples.chunks_mut(block).enumerate() {
        let start = (index * block) as u32;
        let batch: Vec<_> = timeline
            .iter()
            .filter(|e| (start..start + chunk.len() as u32).contains(&e.sample_offset))
            .map(|e| Event {
                sample_offset: e.sample_offset - start,
                ..*e
            })
            .collect();
        inst.process(start as u64, &batch, chunk).unwrap();
    }
    samples
        .into_iter()
        .map(|x| v2::quantize_q4_28(x).unwrap())
        .collect()
}

#[test]
fn partition_reset_and_seed() {
    let events = [
        event(0, 0, NoteOn),
        hit(64, 1, 0.7),
        event(512, 2, NoteOff),
        hit(2048, 0, 0.4),
        hit(2048, 1, 0.9),
        event(2500, 0, Choke),
        event(4096, 0, Reset),
        hit(4160, 0, 0.7),
        event(6143, 0, Reset),
        hit(6144, 0, 0.9),
    ];
    for id in PRESETS {
        let mut inst = instrument(id, 0.3, 42);
        let reference = render(&mut inst, &events, 8193, 4096);
        assert_eq!(&reference[..2047], &reference[4096..6143]);
        assert!(reference[..64].iter().all(|&x| x == 0));
        for size in [1, 64, 512, 2048, 4096] {
            inst.reset();
            assert_eq!(reference, render(&mut inst, &events, 8193, size));
        }
        assert_ne!(
            reference,
            render(&mut instrument(id, 0.3, u64::MAX), &events, 8193, 512)
        );
    }
}

#[test]
fn invalid_requests_events_and_releases() {
    for r in [
        CreateRequest {
            sample_rate_hz: 0,
            ..request()
        },
        CreateRequest {
            channel_count: 2,
            channel_layout: 2,
            ..request()
        },
    ] {
        assert!(Instrument::create(r, &[]).is_err());
    }
    for value in [Value::F64(f64::NAN), Value::F64(2.), Value::Bool(false)] {
        assert!(Instrument::create(
            request(),
            &[OwnedParameter {
                id: "stochastic_amount".into(),
                value
            }]
        )
        .is_err());
    }
    let mut i = instrument(PRESETS[0], 0., 0);
    let mut out = [0.; 64];
    assert!(i.process(1, &[], &mut out).is_err());
    for e in [
        event(0, 0, NoteOff),
        Event {
            note_id: 0,
            ..event(0, 0, NoteOn)
        },
        hit(64, 0, 0.2),
        hit(0, 0, f64::NAN),
        hit(0, 0, 1.1),
        Event {
            note_id: 7,
            ..hit(0, 0, 0.3)
        },
        event(0, 0, Pedal),
    ] {
        assert!(i.process(0, &[e], &mut out).is_err());
    }
    for seq in [0, 1] {
        assert!(i
            .process(0, &[hit(0, 1, 0.5), hit(0, seq, 0.5)], &mut out)
            .is_err());
    }
    i.process(0, &[event(0, 0, NoteOn)], &mut out).unwrap();
    assert!(out.iter().all(|&x| x == 0.));
    assert!(i.process(64, &[event(0, 1, NoteOn)], &mut out).is_err());
    i.process(64, &[event(0, 0, AllNotesOff)], &mut out)
        .unwrap();
    assert!(i.process(128, &[event(0, 0, NoteOff)], &mut out).is_err());
}

fn voice(id: &str, v: f64, len: usize) -> Vec<i32> {
    let c = VoiceContextV1 {
        sample_rate: 48000,
        channel_count: 1,
        voice_start_frame: 0,
        seed: 42,
        frequency_hz: 440.,
        velocity: v,
        gate_frames: 12000,
    };
    let p = [Param {
        id: "preset".into(),
        value: ParamValue::String(id.into()),
    }];
    let mut state = PluginState::create(c, &p).unwrap();
    let mut pcm = vec![0; len];
    for (j, b) in pcm.chunks_mut(2048).enumerate() {
        state.process_block(c, (j * 2048) as u64, &p, b).unwrap();
    }
    pcm
}

#[test]
fn independent_voices_vs_persistent_contact() {
    for (id, modes) in PRESETS.into_iter().zip([128, 512]) {
        let mut inst = instrument(id, 0., 42);
        assert_eq!(inst.engine.bank().mode_count(), modes);
        let first = voice(id, 0.8, 12000);
        let second = voice(id, 0.5, 7904);
        let shared = render(
            &mut inst,
            &[
                event(0, 0, NoteOn),
                hit(0, 1, 0.8),
                event(64, 0, NoteOff),
                event(512, 0, AllNotesOff),
                hit(4096, 0, 0.5),
            ],
            12000,
            2048,
        );
        assert_eq!(&shared[..4096], &first[..4096]);
        assert_ne!(&shared[4096..], second);
        let residual = shared[4096..]
            .iter()
            .zip(&first[4096..])
            .zip(second)
            .map(|((&s, &a), b)| (s as f64 - a as f64 - b as f64) / v2::Q4_28_SCALE)
            .collect::<Vec<_>>();
        let rms = (residual.iter().map(|x| x * x).sum::<f64>() / residual.len() as f64).sqrt();
        println!(
            "{id}: residual RMS {rms:.9}, peak {:.9}",
            residual.iter().copied().map(f64::abs).fold(0., f64::max)
        );
        assert!(rms > 1e-7);
        inst.reset();
        let pair = render(&mut inst, &[hit(0, 0, 0.2), hit(0, 1, 0.9)], 512, 512);
        inst.reset();
        assert_ne!(
            pair,
            render(&mut inst, &[hit(0, 0, 0.9), hit(0, 1, 0.2)], 512, 512)
        );
    }
}
