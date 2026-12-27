use super::*;
use cymbalium_functone::{
    abi::{Param, ParamValue, VoiceContextV1},
    PluginState,
};
use EventType::*;

#[cfg(not(feature = "hihat"))]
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
#[cfg(not(feature = "hihat"))]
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

#[cfg(not(feature = "hihat"))]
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

#[cfg(not(feature = "hihat"))]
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

fn voice(id: &str, v: f64, len: usize, state: Option<&str>) -> Vec<i32> {
    let c = VoiceContextV1 {
        sample_rate: 48000,
        channel_count: 1,
        voice_start_frame: 0,
        seed: 42,
        frequency_hz: 440.,
        velocity: v,
        gate_frames: 12000,
    };
    let mut p = vec![Param {
        id: "preset".into(),
        value: ParamValue::String(id.into()),
    }];
    if let Some(name) = state {
        p.push(Param {
            id: "hihat_state".into(),
            value: ParamValue::String(name.into()),
        });
    }
    let mut state = PluginState::create(c, &p).unwrap();
    let mut pcm = vec![0; len];
    for (j, b) in pcm.chunks_mut(2048).enumerate() {
        state.process_block(c, (j * 2048) as u64, &p, b).unwrap();
    }
    pcm
}

#[cfg(not(feature = "hihat"))]
#[test]
fn independent_voices_vs_persistent_contact() {
    for (id, modes) in PRESETS.into_iter().zip([128, 512]) {
        let mut inst = instrument(id, 0., 42);
        assert_eq!(inst.engine.bank().mode_count(), modes);
        let first = voice(id, 0.8, 12000, None);
        let second = voice(id, 0.5, 7904, None);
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

#[cfg(feature = "hihat")]
mod pair {
    use super::*;

    fn hat() -> Instrument {
        Instrument::create(request(), &[]).unwrap()
    }
    fn pedal(at: u32, seq: u32, p: f64, n: u64) -> Event {
        Event {
            payload0: p.to_bits(),
            payload1: n,
            ..event(at, seq, Pedal)
        }
    }

    #[test]
    fn mapping_and_interrupted_ramp() {
        let mut i = hat();
        assert_eq!(i.engine.dsp.top_bank().mode_count(), 256);
        assert_eq!(i.engine.dsp.bottom_bank().mode_count(), 256);
        let gap = |i: &Instrument, t: f64| i.engine.dsp.eval_gap_m(t / 48000.) * 1000.;
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        close(gap(&i, 0.), -0.18);
        i.process(0, &[pedal(0, 0, 1., 1001)], &mut [0.; 750])
            .unwrap();
        for (frame, mm) in [(0., -0.18), (500.5, 0.60), (1001., 14.)] {
            close(gap(&i, frame), mm);
        }
        for k in 0..2002 {
            let t = k as f64 / 2.;
            let diff = gap(&i, t + 0.5) - gap(&i, t);
            assert!(diff > 0. && diff < 0.014);
        }
        let before = gap(&i, 750.);
        i.process(750, &[pedal(0, 0, 0., 750)], &mut [0.; 20])
            .unwrap();
        close(gap(&i, 750.), before);
        close(gap(&i, 999.5), 0.6);
        close(gap(&i, 1500.), -0.18);
        i.process(770, &[event(1, 0, Reset)], &mut [0.; 8]).unwrap();
        close(gap(&i, 999.), -0.18);
        assert_eq!(i.next, 778);
        for bad in [
            pedal(0, 0, -0.1, 0),
            pedal(0, 0, 1.1, 1),
            pedal(0, 0, f64::NAN, 0),
            pedal(0, 0, 0., u64::MAX),
            Event {
                note_id: 1,
                ..pedal(0, 0, 0., 0)
            },
            Event {
                payload2: 1,
                ..pedal(0, 0, 0., 0)
            },
        ] {
            assert!(i.process(778, &[bad], &mut [0.]).is_err());
        }
    }

    #[test]
    fn partition_and_reset() {
        let e = [
            event(0, 0, NoteOn),
            hit(0, 1, 0.6),
            pedal(64, 2, 1., 1408),
            event(512, 3, NoteOff),
            hit(1536, 4, 0.8),
            pedal(2048, 5, 0., 2048),
            pedal(2560, 6, 0.95, 512),
            pedal(3072, 7, 0., 2250),
            hit(4096, 8, 0.5),
            event(5000, 9, AllNotesOff),
            pedal(6000, 10, 1., 0),
            hit(6144, 11, 0.6),
            event(6144, 12, Choke),
            pedal(6144, 13, 0.5, 1500),
            event(8192, 14, Reset),
            pedal(8192, 15, 1., 0),
            hit(8192, 16, 0.8),
            pedal(8704, 17, 0., 1500),
        ];
        let mut i = hat();
        let expected = render(&mut i, &e, 10241, 4096);
        for block in [1, 64, 512, 2048, 4096] {
            i.reset();
            assert_eq!(render(&mut i, &e, 10241, block), expected);
            assert_eq!(i.next, 10241);
            assert_eq!(i.engine.dsp.diagnostics().chick_events_detected, 1);
            assert!(i.engine.dsp.diagnostics().peak_rim_force_n > 0.);
        }
        let tail = render(
            &mut hat(),
            &[pedal(0, 0, 1., 0), hit(0, 1, 0.8), pedal(512, 0, 0., 1500)],
            2049,
            64,
        );
        assert_eq!(tail, &expected[8192..]);
        i.reset();
        assert_eq!(render(&mut i, &[event(0, 0, NoteOn)], 128, 1), vec![0; 128]);
    }

    #[test]
    fn chick_and_ordered_events() {
        let mut i = hat();
        let chick = render(
            &mut i,
            &[pedal(0, 0, 1., 0), pedal(512, 0, 0., 1200)],
            4096,
            512,
        );
        assert!(chick[..512].iter().all(|&x| x == 0));
        assert!(chick[1712..].iter().any(|&x| x != 0));
        assert_eq!(i.engine.dsp.diagnostics().chick_events_detected, 1);
        let mut r = request();
        r.instance_seed += 1;
        assert_ne!(
            render(
                &mut Instrument::create(r, &[]).unwrap(),
                &[pedal(0, 0, 1., 0), pedal(512, 0, 0., 1200)],
                4096,
                64
            ),
            chick
        );
        // Two steps straddle Strike and Choke. The last opening drives the first substep.
        let ordered = |a, b| {
            render(
                &mut hat(),
                &[
                    pedal(0, 0, a, 0),
                    hit(0, 1, 0.8),
                    event(0, 2, Choke),
                    pedal(0, 3, b, 0),
                ],
                2048,
                64,
            )
        };
        assert_ne!(ordered(0., 1.), ordered(1., 0.));
        let reset = |seq| event(0, seq, Reset);
        assert_eq!(
            render(
                &mut hat(),
                &[
                    pedal(0, 0, 1., 0),
                    hit(0, 1, 0.8),
                    event(0, 2, Choke),
                    reset(3)
                ],
                512,
                64
            ),
            vec![0; 512]
        );
        assert_ne!(
            render(
                &mut hat(),
                &[
                    reset(0),
                    pedal(0, 1, 1., 0),
                    hit(0, 2, 0.8),
                    event(0, 3, Choke)
                ],
                512,
                64
            ),
            vec![0; 512]
        );
    }

    #[test]
    fn static_hits_match_v1_and_restrikes_retain_state() {
        for (position, state) in [(0., "closed"), (0.5, "half_open"), (1., "open")] {
            let one = voice("cy5_hihat_14_pair", 0.8, 4096, Some(state));
            let first = [
                pedal(0, 0, position, 0),
                event(0, 1, NoteOn),
                hit(0, 2, 0.8),
                event(64, 3, NoteOff),
                event(512, 4, AllNotesOff),
            ];
            assert_eq!(render(&mut hat(), &first, 4096, 512), one);
            let mut both = first.to_vec();
            both.push(hit(2048, 5, 0.8));
            let shared = render(&mut hat(), &both, 4096, 512);
            assert_eq!(&shared[..2048], &one[..2048]);
            assert_ne!(&shared[2048..], &one[..2048]);
            assert_ne!(&shared[2048..], &one[2048..]);
        }
    }
}
