//! Unidirectional strike excitation events and Hertz-inspired contact force pulse.
//!
//! Matches `cymbal_lab.strike` (`StrikeEvent`, `compute_contact_duration_s`,
//! `generate_strike_force`) identically in `f64`.

use std::f64::consts::PI;

use crate::error::{CymbaliumError, Result};
use crate::json::{parse_json, JsonValue};
use crate::mode_bank::NormalizationContract;

/// Standard normalized radial strike positions (`r_s / a`).
pub fn zone_default_radius(zone: &str) -> Option<f64> {
    match zone.to_ascii_lowercase().as_str() {
        "bell" => Some(0.18),
        "bow" => Some(0.62),
        "edge" => Some(0.96),
        _ => None,
    }
}

/// A single cymbal strike event.
#[derive(Debug, Clone, PartialEq)]
pub struct StrikeEvent {
    pub time_s: f64,
    pub radius_norm: f64,
    pub angle_rad: f64,
    pub velocity: f64,
    pub stick_hardness: f64,
    pub position_name: Option<String>,
}

impl StrikeEvent {
    /// Construct and validate a strike event.
    pub fn new(
        time_s: f64,
        radius_norm: f64,
        angle_rad: f64,
        velocity: f64,
        stick_hardness: f64,
        position_name: Option<String>,
    ) -> Result<Self> {
        let ev = Self {
            time_s,
            radius_norm,
            angle_rad,
            velocity,
            stick_hardness,
            position_name,
        };
        ev.validate()?;
        Ok(ev)
    }

    /// Construct a strike event at a named zone (`"bell"`, `"bow"`, or `"edge"`).
    pub fn at_zone(
        zone: &str,
        time_s: f64,
        velocity: f64,
        stick_hardness: f64,
        angle_rad: f64,
    ) -> Result<Self> {
        let r = zone_default_radius(zone).ok_or_else(|| {
            CymbaliumError::InvalidParameter(format!(
                "unknown zone '{zone}' (expected 'bell', 'bow', or 'edge')"
            ))
        })?;
        Self::new(
            time_s,
            r,
            angle_rad,
            velocity,
            stick_hardness,
            Some(zone.to_ascii_lowercase()),
        )
    }

    /// Validate event bounds and finiteness.
    pub fn validate(&self) -> Result<()> {
        if !self.time_s.is_finite() || self.time_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "strike time_s must be finite and >= 0, got {}",
                self.time_s
            )));
        }
        if !self.radius_norm.is_finite() || !(0.0..=1.0).contains(&self.radius_norm) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "strike radius_norm must be in [0, 1], got {}",
                self.radius_norm
            )));
        }
        if !self.angle_rad.is_finite() {
            return Err(CymbaliumError::InvalidParameter(format!(
                "strike angle_rad must be finite, got {}",
                self.angle_rad
            )));
        }
        if !self.velocity.is_finite() || !(0.0..=1.0).contains(&self.velocity) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "strike velocity must be in [0, 1], got {}",
                self.velocity
            )));
        }
        if !self.stick_hardness.is_finite() || !(0.0..=1.0).contains(&self.stick_hardness) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "strike stick_hardness must be in [0, 1], got {}",
                self.stick_hardness
            )));
        }
        Ok(())
    }

    /// Apply preset zone adaptation (matching `cymbal_lab.engine._adapt_events`).
    pub fn adapt_to_contract(&self, norm: &NormalizationContract) -> Self {
        let mut r_new = self.radius_norm;
        let mut h_scale = norm.stick_hardness_scale;
        let mut v_new = self.velocity;
        let bell_trim = 10.0_f64.powf(norm.bell_level_trim_db / 20.0);

        let pos_str = self.position_name.as_deref();
        if pos_str == Some("bell") || self.radius_norm < 0.25 {
            r_new = norm.bell_radius_norm;
            h_scale = norm.stick_hardness_scale * norm.bell_hardness_scale;
            if norm.bell_level_trim_db.abs() > 1e-6 {
                v_new = (self.velocity * bell_trim).clamp(0.02, 1.0);
            }
        } else if pos_str == Some("edge") || self.radius_norm > 0.88 {
            r_new = norm.edge_radius_norm;
        } else if pos_str == Some("bow") {
            r_new = norm.bow_radius_norm;
        }

        Self {
            time_s: self.time_s,
            radius_norm: r_new,
            angle_rad: self.angle_rad,
            velocity: v_new,
            stick_hardness: (self.stick_hardness * h_scale).clamp(0.08, 1.0),
            position_name: self.position_name.clone(),
        }
    }
}

/// Compute effective unidirectional stick-cymbal contact duration `T_c` [s].
pub fn compute_contact_duration_s(
    velocity: f64,
    stick_hardness: f64,
    contact_time_ms_base: f64,
) -> f64 {
    let v_eff = velocity.max(0.05);
    let hardness_factor = 2.20 - 1.70 * stick_hardness;
    let velocity_factor = (0.50 / v_eff).powf(0.22);
    let t_c_ms = contact_time_ms_base * hardness_factor * velocity_factor;
    t_c_ms.max(0.08) * 1e-3
}

/// Generate the smooth Hertz-inspired unidirectional contact force pulse `F[n]`.
///
/// Matches `cymbal_lab.strike.generate_strike_force` identically:
/// - Zero velocity -> empty pulse
/// - Skewed `sin(pi * u^skew)^1.5` profile normalized so `sum(pulse) * dt == velocity^1.35`.
pub fn generate_strike_force(
    event: &StrikeEvent,
    sample_rate: u32,
    contact_time_ms_base: f64,
) -> Vec<f64> {
    if event.velocity <= 0.0 {
        return Vec::new();
    }
    let sr = sample_rate as f64;
    let t_c =
        compute_contact_duration_s(event.velocity, event.stick_hardness, contact_time_ms_base);
    let n_samples = ((t_c * sr).round_ties_even() as isize).max(4) as usize;
    let skew = 0.72 + 0.20 * event.stick_hardness;

    let mut pulse = Vec::with_capacity(n_samples);
    let mut sum = 0.0_f64;
    for i in 0..n_samples {
        let u = (i as f64 + 0.5) / (n_samples as f64);
        let val = (PI * u.powf(skew)).sin().powf(1.5);
        pulse.push(val);
        sum += val;
    }

    let dt = 1.0 / sr;
    let impulse = sum * dt;
    let target_impulse = event.velocity.powf(1.35);
    if impulse > 0.0 {
        let scale = target_impulse / impulse;
        for p in &mut pulse {
            *p *= scale;
        }
    }
    pulse
}

/// Parsed JSON event sequence file for CLI rendering.
#[derive(Debug, Clone)]
pub struct EventSequenceFile {
    pub duration_s: Option<f64>,
    pub adapt_zones: bool,
    pub events: Vec<StrikeEvent>,
}

/// Parse a JSON event list (either `{ "duration_s": ..., "events": [...] }` or bare `[...]`).
pub fn parse_events_json(input: &str) -> Result<EventSequenceFile> {
    let val = parse_json(input)?;
    let (duration_s, adapt_zones, arr) = match &val {
        JsonValue::Array(items) => (None, false, items.as_slice()),
        JsonValue::Object(_) => {
            let dur = val.opt_f64("duration_s")?;
            if let Some(d) = dur {
                if d < 0.0 {
                    return Err(CymbaliumError::InvalidParameter(format!(
                        "duration_s must be >= 0, got {d}"
                    )));
                }
            }
            let adapt = val.opt_bool("adapt_zones")?.unwrap_or(false);
            let items = val
                .get("events")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| CymbaliumError::Json("missing 'events' array".into()))?;
            (dur, adapt, items)
        }
        _ => {
            return Err(CymbaliumError::Json(
                "event file must be a JSON array or an object with 'events'".into(),
            ));
        }
    };

    let mut events = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(CymbaliumError::Json(format!(
                "events[{i}] must be a JSON object"
            )));
        }
        let time_s = item
            .req_f64("time_s")
            .map_err(|_| CymbaliumError::Json(format!("events[{i}] missing valid 'time_s'")))?;
        let zone = match item.opt_str("zone")? {
            Some(z) => Some(z.to_owned()),
            None => item.opt_str("position_name")?.map(ToOwned::to_owned),
        };
        if let Some(z) = &zone {
            if zone_default_radius(z).is_none() {
                return Err(CymbaliumError::InvalidParameter(format!(
                    "events[{i}] has unknown zone '{z}' (expected 'bell', 'bow', or 'edge')"
                )));
            }
        }
        let radius_norm = match item.opt_f64("radius_norm")? {
            Some(r) => r,
            None => zone
                .as_deref()
                .and_then(zone_default_radius)
                .unwrap_or(0.62),
        };
        let angle_rad = item.opt_f64("angle_rad")?.unwrap_or(0.0);
        let velocity = item.opt_f64("velocity")?.unwrap_or(0.70);
        let stick_hardness = item.opt_f64("stick_hardness")?.unwrap_or(0.65);

        events.push(StrikeEvent::new(
            time_s,
            radius_norm,
            angle_rad,
            velocity,
            stick_hardness,
            zone,
        )?);
    }

    Ok(EventSequenceFile {
        duration_s,
        adapt_zones,
        events,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_event_files_and_out_of_range_values() {
        // Negative time
        assert!(parse_events_json(r#"[{"time_s": -0.1, "velocity": 0.5}]"#).is_err());
        // Velocity > 1.0
        assert!(parse_events_json(r#"[{"time_s": 0.1, "velocity": 1.5}]"#).is_err());
        // Wrong type for velocity
        assert!(parse_events_json(r#"[{"time_s": 0.1, "velocity": "loud"}]"#).is_err());
        // Radius out of [0, 1]
        assert!(parse_events_json(r#"[{"time_s": 0.1, "radius_norm": 1.2}]"#).is_err());
        // Unknown zone
        assert!(parse_events_json(r#"[{"time_s": 0.1, "zone": "china"}]"#).is_err());
        // Negative duration_s
        assert!(parse_events_json(r#"{"duration_s": -1.0, "events": []}"#).is_err());
        // Duplicate key in event object
        assert!(parse_events_json(r#"[{"time_s": 0.1, "time_s": 0.2}]"#).is_err());
    }
}
