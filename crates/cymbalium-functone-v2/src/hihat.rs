//! Runtime control of the existing oversampled dual-shell engine.
#![forbid(unsafe_code)]
use super::*;
use cymbalium_core::{ComputeBackend, HiHatConfig, HiHatEngine, HiHatPreset, PedalControlPoint};

const PRESET: &str = "cy5_hihat_14_pair";

fn gap_mm(p: f64) -> f64 {
    if p <= 0.5 {
        -0.18 + p * 1.56
    } else {
        0.60 + (p - 0.5) * 26.8
    }
}

#[derive(Default)]
struct Ramp {
    start: u64,
    from: f64,
    target: f64,
    frames: u64,
}
impl Ramp {
    fn position(&self, now: u64) -> f64 {
        let elapsed = now - self.start;
        if elapsed >= self.frames {
            self.target
        } else {
            self.from + (self.target - self.from) * (elapsed as f64 / self.frames as f64)
        }
    }
}

pub(super) struct Pair {
    pub(super) dsp: Box<HiHatEngine>,
    // Audio frames relative to the last DSP reset, independent of Process partitions.
    frame: u64,
    ramp: Ramp,
}

impl Pair {
    pub(super) fn new(r: CreateRequest, params: &[OwnedParameter]) -> Result<Self, Status> {
        for param in params {
            if param.id != "preset" || !matches!(&param.value, Value::String(s) if s == PRESET) {
                return Err(Status::InvalidRequest);
            }
        }
        let preset = HiHatPreset::from_memory_embedded(
            include_str!("../../../presets/cy5_hihat_14_pair.json"),
            include_str!("../../../assets/modes/cy5_hihat_14_top.cmym.json"),
            include_bytes!("../../../assets/modes/cy5_hihat_14_top.cmym.bin"),
            include_str!("../../../assets/modes/cy5_hihat_14_bottom.cmym.json"),
            include_bytes!("../../../assets/modes/cy5_hihat_14_bottom.cmym.bin"),
        )
        .map_err(|_| Status::PluginError)?;
        let mut cfg = HiHatConfig::new(r.sample_rate_hz).with_backend(ComputeBackend::F32);
        cfg.chick_seed = r.instance_seed.wrapping_add(707);
        let dsp = Box::new(HiHatEngine::new(&preset, cfg).map_err(|_| Status::Unsupported)?);
        let mut pair = Self {
            dsp,
            frame: 0,
            ramp: Ramp::default(),
        };
        pair.pedal(0., 0)?;
        Ok(pair)
    }

    pub(super) fn reset(&mut self) {
        self.frame = 0;
        self.dsp.reset();
        self.dsp
            .set_choke_time(None)
            .expect("clearing choke is valid");
        self.ramp = Ramp::default();
        self.pedal(0., 0).expect("closed gap is valid");
    }

    pub(super) fn pedal(&mut self, target: f64, frames: u64) -> Result<(), Status> {
        let from = self.ramp.position(self.frame);
        let rate = self.dsp.sample_rate() as f64;
        let point = |frame: f64, p: f64| PedalControlPoint {
            time_s: frame / rate,
            gap_mm: gap_mm(p),
        };
        let start = self.frame as f64;
        let a = point(start, from);
        let b = point(start + frames as f64, target);
        // Convert the normalized line into at most two physical gap segments.
        // Preserve fractional crossing time for the internal 2x contact solver.
        if frames == 0 {
            self.dsp.set_pedal_trajectory(&[b])
        } else if (from < 0.5 && target > 0.5) || (from > 0.5 && target < 0.5) {
            let crossing = start + frames as f64 * ((0.5 - from) / (target - from));
            self.dsp.set_pedal_trajectory(&[a, point(crossing, 0.5), b])
        } else {
            self.dsp.set_pedal_trajectory(&[a, b])
        }
        .map_err(|_| Status::InvalidBuffer)?;
        self.ramp = Ramp {
            start: self.frame,
            from,
            target,
            frames,
        };
        Ok(())
    }

    pub(super) fn render_block(&mut self, out: &mut [f64]) {
        self.dsp.render_block(out);
        self.frame += out.len() as u64;
    }
}
