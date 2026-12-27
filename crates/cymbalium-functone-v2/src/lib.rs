//! Persistent, mono Functone instrument. One engine per Guest Store.
#![cfg(any(target_arch = "wasm32", test))]
#[cfg(not(feature = "external-input"))]
use cymbalium_core::StrikeEvent;
#[cfg(all(not(feature = "hihat"), not(feature = "external-input")))]
use cymbalium_core::{
    ComputeBackend, CymbalEngine, CymbalEngineConfig, CymbalPreset, QualityTier, StochasticConfig,
};
use functone_plugin_api::v2::{self, CreateRequest, Event, EventType, Status};
#[cfg(feature = "external-input")]
use functone_plugin_sdk::OwnedParameter;
#[cfg(not(feature = "external-input"))]
use functone_plugin_sdk::{OwnedParameter, ParameterValueOwned as Value};
use std::collections::BTreeSet;

#[allow(unsafe_code)] // Only the ABI's unmangled export names.
mod guest;

#[cfg(all(feature = "hihat", not(feature = "external-input")))]
mod hihat;

#[cfg(feature = "external-input")]
mod external_input;

#[cfg(all(not(feature = "hihat"), not(feature = "external-input")))]
macro_rules! bank {
    ($id:literal) => {
        (
            include_str!(concat!("../../../assets/modes/", $id, ".cmym.json")),
            include_bytes!(concat!("../../../assets/modes/", $id, ".cmym.bin")).as_slice(),
        )
    };
}

#[cfg(not(feature = "external-input"))]
struct Instrument {
    #[cfg(not(feature = "hihat"))]
    initial: Box<CymbalEngine>,
    #[cfg(not(feature = "hihat"))]
    engine: Box<CymbalEngine>,
    #[cfg(feature = "hihat")]
    engine: hihat::Pair,
    active: BTreeSet<u64>,
    next: u64,
    maximum: u32,
}

#[cfg(not(feature = "external-input"))]
impl Instrument {
    fn create(r: CreateRequest, params: &[OwnedParameter]) -> Result<Self, Status> {
        r.validate().map_err(|_| Status::InvalidRequest)?;
        if r.channel_count != 1 || r.asset_count != 0 {
            return Err(Status::Unsupported);
        }
        Self::from_config(r, params)
    }

    #[cfg(feature = "hihat")]
    fn from_config(r: CreateRequest, params: &[OwnedParameter]) -> Result<Self, Status> {
        Ok(Self {
            engine: hihat::Pair::new(r, params)?,
            active: BTreeSet::new(),
            next: 0,
            maximum: r.maximum_block_frames,
        })
    }

    #[cfg(not(feature = "hihat"))]
    fn from_config(r: CreateRequest, params: &[OwnedParameter]) -> Result<Self, Status> {
        let mut id = "cy1_plate_128";
        let mut amount = 0.0;
        for p in params {
            match (p.id.as_str(), &p.value) {
                ("preset", Value::String(s)) => id = s,
                ("stochastic_amount", Value::F64(a)) if (0.0..=1.0).contains(a) => amount = *a,
                _ => return Err(Status::InvalidRequest),
            }
        }
        let preset = match id {
            "cy1_plate_128" => CymbalPreset::from_memory_embedded(
                Some(include_str!("../../../presets/cy1_plate_128.json")),
                bank!("cy1_plate_128"),
                None,
                None,
            ),
            "cy4_natural_ride" => CymbalPreset::from_memory_embedded(
                Some(include_str!("../../../presets/cy4_natural_ride.json")),
                bank!("cy4_natural_ride"),
                Some(bank!("cy4_natural_ride_base")),
                None,
            ),
            _ => return Err(Status::InvalidRequest),
        }
        .map_err(|_| Status::PluginError)?;
        let mut cfg = CymbalEngineConfig::new(r.sample_rate_hz, QualityTier::Standard);
        cfg.backend = ComputeBackend::F32;
        cfg.enable_runtime_choke = true;
        if amount > 1e-9 {
            // Match CY7a's static stochastic_amount mapping. All u64 seeds are legal.
            let mut s = StochasticConfig::medium();
            s.enabled = true;
            s.randomness = 1.;
            s.excitation_noise = 0.40 * amount;
            s.strike_variation = 0.45 * amount;
            s.modal_diffusion = 0.65 * amount;
            s.modal_drift = 0.;
            s.shimmer = 0.;
            s.instrument_seed = r.instance_seed.wrapping_add(101);
            s.performance_seed = r.instance_seed.wrapping_add(202);
            s.noise_seed = r.instance_seed.wrapping_add(303);
            cfg.stochastic = s;
        }
        let engine = Box::new(CymbalEngine::new(&preset, cfg).map_err(|_| Status::Unsupported)?);
        Ok(Self {
            initial: engine.clone(),
            engine,
            active: BTreeSet::new(),
            next: 0,
            maximum: r.maximum_block_frames,
        })
    }

    fn reset(&mut self) {
        // Restore the choke latch and every seeded stream, including strike variation.
        #[cfg(feature = "hihat")]
        self.engine.reset();
        #[cfg(not(feature = "hihat"))]
        self.engine.clone_from(&self.initial);
        self.active.clear();
        self.next = 0;
    }

    fn apply(&mut self, e: &Event) -> Result<(), Status> {
        match e.event_type {
            EventType::NoteOn if self.active.insert(e.note_id) => (),
            EventType::NoteOff if self.active.remove(&e.note_id) => (),
            EventType::AllNotesOff => self.active.clear(),
            EventType::Reset => self.reset(),
            #[cfg(feature = "hihat")]
            EventType::Pedal if e.note_id == 0 => {
                self.engine.pedal(f64::from_bits(e.payload0), e.payload1)?
            }
            #[cfg(feature = "hihat")]
            EventType::Choke if e.note_id == 0 && e.payload0 == 0 => {
                self.engine.dsp.trigger_choke_at_offset(0)
            }
            #[cfg(not(feature = "hihat"))]
            EventType::Choke if e.note_id == 0 && e.payload0 == 0 => self
                .engine
                .trigger_choke_at_offset(0)
                .map_err(|_| Status::PluginError)?,
            EventType::Strike
                if e.payload1 == 0
                    && e.payload2 == 0
                    && (e.note_id == 0 || self.active.contains(&e.note_id)) =>
            {
                #[cfg(feature = "hihat")]
                let (engine, radius) = (&mut self.engine.dsp, 0.78);
                #[cfg(not(feature = "hihat"))]
                let (engine, radius) = (&mut self.engine, 0.62);
                let hit = StrikeEvent::new(0., radius, 0., f64::from_bits(e.payload0), 0.65, None)
                    .map_err(|_| Status::InvalidBuffer)?;
                engine
                    .schedule_strike_at_offset(0, &hit)
                    .map_err(|_| Status::PluginError)?;
            }
            _ => return Err(Status::InvalidBuffer),
        }
        Ok(())
    }

    fn process(&mut self, start: u64, events: &[Event], out: &mut [f64]) -> Result<(), Status> {
        if start != self.next || out.is_empty() || out.len() > self.maximum as usize {
            return Err(Status::InvalidRequest);
        }
        let end = start
            .checked_add(out.len() as u64)
            .ok_or(Status::InvalidRequest)?;
        v2::validate_event_batch(events, out.len() as u32).map_err(|_| Status::InvalidBuffer)?;
        let mut cursor = 0;
        for e in events {
            let at = e.sample_offset as usize;
            #[cfg(feature = "hihat")]
            if e.event_type == EventType::Pedal
                && (start + at as u64).checked_add(e.payload1).is_none()
            {
                return Err(Status::InvalidBuffer);
            }
            if cursor < at {
                self.engine.render_block(&mut out[cursor..at]);
            }
            self.apply(e)?;
            cursor = at;
        }
        self.engine.render_block(&mut out[cursor..]);
        // A Reset event rewinds only engine-local time.
        self.next = end;
        Ok(())
    }
}

#[cfg(feature = "external-input")]
type Instrument = external_input::Resonator;

#[cfg(all(test, not(target_arch = "wasm32"), not(feature = "external-input")))]
mod tests;
