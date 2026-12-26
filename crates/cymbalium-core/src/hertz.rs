//! Bidirectional Hertz + Lankarani–Nikravesh hysteresis stick-cymbal contact model.
//!
//! Faithfully ports `cymbal_lab.bidirectional_strike` in `f64` scalar precision:
//! - Strictly unilateral compression-only contact force `F_c >= 0` (zero tensile force)
//! - Nonlinear Hertzian indentation law `K_H * alpha^(3/2)` with Lankarani–Nikravesh
//!   hysteresis damping `1 + mu_H * alpha_dot`, `mu_H = 0.75*(1 - e^2) / max(v_rel_0, 0.05)`
//! - Substep integration (`substeps = 4`, 192 kHz at 48 kHz audio rate) coupling stick
//!   `(x_s, v_s)` with live SI modal surface displacement/velocity `(w(r,theta), w_dot(r,theta))`
//! - Naturally captures multiple contact bounces, re-contact, and vibrating re-strikes
//! - Tracks full contact diagnostics including contact duration, peak force, impulse,
//!   bounces, contact end time, and mechanical energy balance (`KE_in`, `KE_rebound`, `W_in`)

use crate::error::{CymbaliumError, Result};
use crate::json::JsonValue;
use crate::strike::StrikeEvent;

/// Physical parameters for the bidirectional Hertz stick-cymbal contact model.
#[derive(Debug, Clone, PartialEq)]
pub struct HertzStickParams {
    /// Effective modal mass of the stick tip [kg] (typical drumstick tip: 0.020..0.030 kg).
    pub stick_mass_kg: f64,
    /// Base Hertz contact stiffness `K_H` at medium hardness [N / m^(3/2)].
    pub contact_stiffness_base: f64,
    /// Coefficient of restitution `e` in `(0, 1]` (controls Lankarani–Nikravesh hysteresis loss).
    pub restitution_coeff: f64,
    /// Stick impact velocity at `velocity = 1.0` [m/s].
    pub max_impact_velocity_m_s: f64,
    /// Velocity curve exponent (`v0 = max_impact_velocity_m_s * velocity^velocity_exponent`).
    pub velocity_exponent: f64,
    /// Number of contact substeps per audio sample (4 -> 192 kHz at 48 kHz audio rate).
    pub substeps: usize,
    /// Maximum contact tracking window per strike [ms].
    pub max_contact_window_ms: f64,
    /// Clearance behind cymbal surface before declaring clean rebound separation [m].
    pub clearance_m: f64,
}

impl Default for HertzStickParams {
    fn default() -> Self {
        Self {
            stick_mass_kg: 0.025,
            contact_stiffness_base: 8.5e7,
            restitution_coeff: 0.62,
            max_impact_velocity_m_s: 6.0,
            velocity_exponent: 1.20,
            substeps: 4,
            max_contact_window_ms: 6.0,
            clearance_m: 2.0e-5,
        }
    }
}

impl HertzStickParams {
    /// Validate physical bounds and finiteness of all stick contact parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.stick_mass_kg.is_finite() || !(1e-4..=1.0).contains(&self.stick_mass_kg) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "stick_mass_kg must be in [1e-4, 1.0], got {}",
                self.stick_mass_kg
            )));
        }
        if !self.contact_stiffness_base.is_finite() || self.contact_stiffness_base <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "contact_stiffness_base must be finite and > 0, got {}",
                self.contact_stiffness_base
            )));
        }
        if !self.restitution_coeff.is_finite() || !(0.01..=1.0).contains(&self.restitution_coeff) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "restitution_coeff must be in [0.01, 1.0], got {}",
                self.restitution_coeff
            )));
        }
        if !self.max_impact_velocity_m_s.is_finite()
            || !(0.1..=50.0).contains(&self.max_impact_velocity_m_s)
        {
            return Err(CymbaliumError::InvalidParameter(format!(
                "max_impact_velocity_m_s must be in [0.1, 50.0], got {}",
                self.max_impact_velocity_m_s
            )));
        }
        if !self.velocity_exponent.is_finite() || !(0.1..=4.0).contains(&self.velocity_exponent) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "velocity_exponent must be in [0.1, 4.0], got {}",
                self.velocity_exponent
            )));
        }
        if !(1..=32).contains(&self.substeps) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "substeps must be in 1..=32, got {}",
                self.substeps
            )));
        }
        if !self.max_contact_window_ms.is_finite()
            || !(0.2..=50.0).contains(&self.max_contact_window_ms)
        {
            return Err(CymbaliumError::InvalidParameter(format!(
                "max_contact_window_ms must be in [0.2, 50.0], got {}",
                self.max_contact_window_ms
            )));
        }
        if !self.clearance_m.is_finite() || self.clearance_m < 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "clearance_m must be finite and >= 0, got {}",
                self.clearance_m
            )));
        }
        Ok(())
    }

    /// Parse `HertzStickParams` from a JSON object (missing fields fall back to `Default`).
    pub fn from_json(obj: &JsonValue) -> Result<Self> {
        let mut p = Self::default();
        if obj.as_object().is_none() {
            return Err(CymbaliumError::Json(
                "hertz_stick must be a JSON object".into(),
            ));
        }
        if let Some(v) = obj.opt_f64("stick_mass_kg")? {
            p.stick_mass_kg = v;
        }
        if let Some(v) = obj.opt_f64("contact_stiffness_base")? {
            p.contact_stiffness_base = v;
        }
        if let Some(v) = obj.opt_f64("restitution_coeff")? {
            p.restitution_coeff = v;
        }
        if let Some(v) = obj.opt_f64("max_impact_velocity_m_s")? {
            p.max_impact_velocity_m_s = v;
        }
        if let Some(v) = obj.opt_f64("velocity_exponent")? {
            p.velocity_exponent = v;
        }
        if let Some(v) = obj.opt_u64("substeps")? {
            p.substeps = v as usize;
        }
        if let Some(v) = obj.opt_f64("max_contact_window_ms")? {
            p.max_contact_window_ms = v;
        }
        if let Some(v) = obj.opt_f64("clearance_m")? {
            p.clearance_m = v;
        }
        p.validate()?;
        Ok(p)
    }
}

/// Map normalized `stick_hardness` in `[0, 1]` to effective Hertz stiffness `K_H` [N / m^(3/2)].
///
/// Exact match with Python `cymbal_lab.bidirectional_strike._stick_stiffness_for_hardness`.
#[inline]
pub fn stick_stiffness_for_hardness(stick_hardness: f64, base_stiffness: f64) -> f64 {
    let h = stick_hardness.clamp(0.0, 1.0);
    base_stiffness * 10.0_f64.powf(-1.1 + 1.75 * h)
}

/// Physical diagnostics recorded for each resolved bidirectional Hertz stick contact.
#[derive(Debug, Clone, PartialEq)]
pub struct StrikeContactDiagnostic {
    pub strike_index: usize,
    pub time_s: f64,
    pub zone: Option<String>,
    pub velocity_param: f64,
    pub approach_speed_m_s: f64,
    pub cymbal_disp_at_impact_mm: f64,
    pub cymbal_vel_at_impact_m_s: f64,
    pub effective_rel_speed_m_s: f64,
    pub contact_duration_ms: f64,
    pub peak_force_n: f64,
    pub total_impulse_ns: f64,
    pub num_contact_bounces: usize,
    pub rebound_speed_m_s: f64,
    pub min_force_n: f64,
    pub contact_end_time_s: f64,
    pub stick_ke_initial_j: f64,
    pub stick_ke_rebound_j: f64,
    pub input_work_j: f64,
}

/// Live stateful bidirectional Hertz stick contact stepping sample-by-sample alongside
/// the modal resonator (guarantees strict block-size invariance!).
#[derive(Debug, Clone)]
pub(crate) struct ActiveHertzContact {
    strike_index: usize,
    time_s: f64,
    zone: Option<String>,
    velocity_param: f64,
    approach_speed_m_s: f64,
    cymbal_disp_at_impact_mm: f64,
    cymbal_vel_at_impact_m_s: f64,
    stick_mass_kg: f64,
    clearance_m: f64,
    substeps: usize,
    dt_sub: f64,
    k_h: f64,
    mu_h: f64,
    x_s: f64,
    v_s: f64,
    /// SI spatial vector `phi_si[k] = spatial_response[k] / sqrt(shell_mass_kg)` for active modes.
    phi_si: Vec<f64>,
    /// Pre-multiplied `(b_sub_re * phi_si, b_sub_im * phi_si)` for active modes.
    b_sub_phi_re: Vec<f64>,
    b_sub_phi_im: Vec<f64>,
    /// Hard upper bound sample index for contact window.
    window_end_sample: u64,
    // Running diagnostic accumulators
    peak_force_n: f64,
    min_force_n: f64,
    total_impulse_ns: f64,
    input_work_j: f64,
    contact_substeps: usize,
    in_contact_prev: bool,
    bounces: usize,
    has_ever_touched: bool,
    last_contact_sample: u64,
}

impl ActiveHertzContact {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin(
        strike_index: usize,
        event: &StrikeEvent,
        params: &HertzStickParams,
        start_sample: u64,
        sample_rate: u32,
        phi_si: Vec<f64>,
        b_sub_re: &[f64],
        b_sub_im: &[f64],
        z_si_re: &[f64],
        z_si_im: &[f64],
        sigma: &[f64],
        omega_d: &[f64],
    ) -> Self {
        let m = phi_si.len();
        let mut w_imp = 0.0_f64;
        let mut wdot_imp = 0.0_f64;
        for k in 0..m {
            let q_k = -z_si_im[k] / omega_d[k];
            let v_k = z_si_re[k] + (sigma[k] / omega_d[k]) * z_si_im[k];
            w_imp += phi_si[k] * q_k;
            wdot_imp += phi_si[k] * v_k;
        }

        let v0 = params.max_impact_velocity_m_s * event.velocity.powf(params.velocity_exponent);
        let v_rel_0 = (v0 - wdot_imp).max(0.2 * v0);
        let k_h = stick_stiffness_for_hardness(event.stick_hardness, params.contact_stiffness_base);
        let mu_h =
            0.75 * (1.0 - params.restitution_coeff * params.restitution_coeff) / v_rel_0.max(0.05);

        let dt = 1.0 / (sample_rate as f64);
        let dt_sub = dt / (params.substeps as f64);
        let max_win_samples =
            (params.max_contact_window_ms * 1e-3 * (sample_rate as f64)).round_ties_even() as u64;

        let mut b_sub_phi_re = Vec::with_capacity(m);
        let mut b_sub_phi_im = Vec::with_capacity(m);
        for k in 0..m {
            b_sub_phi_re.push(b_sub_re[k] * phi_si[k]);
            b_sub_phi_im.push(b_sub_im[k] * phi_si[k]);
        }

        Self {
            strike_index,
            time_s: event.time_s,
            zone: event.position_name.clone(),
            velocity_param: event.velocity,
            approach_speed_m_s: v0,
            cymbal_disp_at_impact_mm: w_imp * 1000.0,
            cymbal_vel_at_impact_m_s: wdot_imp,
            stick_mass_kg: params.stick_mass_kg,
            clearance_m: params.clearance_m,
            substeps: params.substeps,
            dt_sub,
            k_h,
            mu_h,
            x_s: w_imp,
            v_s: v0,
            phi_si,
            b_sub_phi_re,
            b_sub_phi_im,
            window_end_sample: start_sample + max_win_samples.max(1),
            peak_force_n: 0.0,
            min_force_n: 0.0,
            total_impulse_ns: 0.0,
            input_work_j: 0.0,
            contact_substeps: 0,
            in_contact_prev: false,
            bounces: 0,
            has_ever_touched: false,
            last_contact_sample: start_sample,
        }
    }

    /// Advance one audio sample (`substeps` internal contact steps) coupling stick & `z_si`.
    ///
    /// Returns `(avg_force_n, separated)` where `avg_force_n` is the mean compression force
    /// over this sample and `separated` indicates the stick has cleanly rebounded or the
    /// contact window has ended.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_sample(
        &mut self,
        sample_idx: u64,
        a_sub_re: &[f64],
        a_sub_im: &[f64],
        z_si_re: &mut [f64],
        z_si_im: &mut [f64],
        sigma: &[f64],
        omega_d: &[f64],
    ) -> (f64, bool) {
        let m = self.phi_si.len();
        let inv_m_stick = 1.0 / self.stick_mass_kg;
        let mut f_sum = 0.0_f64;
        let mut w_s_last = 0.0_f64;
        let mut wdot_s_last = 0.0_f64;

        for _ in 0..self.substeps {
            let mut w_s = 0.0_f64;
            let mut wdot_s = 0.0_f64;
            for k in 0..m {
                let q_k = -z_si_im[k] / omega_d[k];
                let v_k = z_si_re[k] + (sigma[k] / omega_d[k]) * z_si_im[k];
                w_s += self.phi_si[k] * q_k;
                wdot_s += self.phi_si[k] * v_k;
            }
            w_s_last = w_s;
            wdot_s_last = wdot_s;

            let alpha = self.x_s - w_s;
            let alpha_dot = self.v_s - wdot_s;
            let f_c = if alpha > 0.0 {
                let f_raw = self.k_h * alpha.powf(1.5) * (1.0 + self.mu_h * alpha_dot);
                if f_raw > 0.0 {
                    f_raw
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if f_c > 0.0 {
                self.contact_substeps += 1;
                self.has_ever_touched = true;
                self.last_contact_sample = sample_idx;
                if !self.in_contact_prev {
                    self.bounces += 1;
                }
                self.in_contact_prev = true;
                if f_c > self.peak_force_n {
                    self.peak_force_n = f_c;
                }
                self.total_impulse_ns += f_c * self.dt_sub;
                self.input_work_j += f_c * wdot_s * self.dt_sub;
            } else {
                self.in_contact_prev = false;
            }
            if f_c < self.min_force_n {
                self.min_force_n = f_c;
            }

            // Symplectic semi-implicit update for stick + exact ZOH update for cymbal modes
            self.v_s -= (f_c * inv_m_stick) * self.dt_sub;
            self.x_s += self.v_s * self.dt_sub;

            for k in 0..m {
                let zr = z_si_re[k];
                let zi = z_si_im[k];
                let ar = a_sub_re[k];
                let ai = a_sub_im[k];
                z_si_re[k] = ar * zr - ai * zi + self.b_sub_phi_re[k] * f_c;
                z_si_im[k] = ar * zi + ai * zr + self.b_sub_phi_im[k] * f_c;
            }

            f_sum += f_c;
        }

        let separated = (self.has_ever_touched
            && (self.x_s - w_s_last) < -self.clearance_m
            && self.v_s < wdot_s_last)
            || (sample_idx + 1 >= self.window_end_sample);

        (f_sum / (self.substeps as f64), separated)
    }

    pub(crate) fn finalize(self, sample_rate: u32) -> StrikeContactDiagnostic {
        let ke_init = 0.5 * self.stick_mass_kg * self.approach_speed_m_s * self.approach_speed_m_s;
        let ke_reb = 0.5 * self.stick_mass_kg * self.v_s * self.v_s;
        StrikeContactDiagnostic {
            strike_index: self.strike_index,
            time_s: self.time_s,
            zone: self.zone,
            velocity_param: self.velocity_param,
            approach_speed_m_s: self.approach_speed_m_s,
            cymbal_disp_at_impact_mm: self.cymbal_disp_at_impact_mm,
            cymbal_vel_at_impact_m_s: self.cymbal_vel_at_impact_m_s,
            effective_rel_speed_m_s: self.approach_speed_m_s - self.cymbal_vel_at_impact_m_s,
            contact_duration_ms: (self.contact_substeps as f64) * self.dt_sub * 1000.0,
            peak_force_n: self.peak_force_n,
            total_impulse_ns: self.total_impulse_ns,
            num_contact_bounces: self.bounces,
            rebound_speed_m_s: -self.v_s,
            min_force_n: self.min_force_n,
            contact_end_time_s: ((self.last_contact_sample + 1) as f64) / (sample_rate as f64),
            stick_ke_initial_j: ke_init,
            stick_ke_rebound_j: ke_reb,
            input_work_j: self.input_work_j,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    #[test]
    fn stiffness_increases_monotonically_with_hardness() {
        let k_soft = stick_stiffness_for_hardness(0.1, 8.5e7);
        let k_med = stick_stiffness_for_hardness(0.65, 8.5e7);
        let k_hard = stick_stiffness_for_hardness(1.0, 8.5e7);
        assert!(k_soft < k_med && k_med < k_hard);
    }

    #[test]
    fn rejects_invalid_hertz_params() {
        let p = HertzStickParams {
            restitution_coeff: 1.2,
            ..Default::default()
        };
        assert!(p.validate().is_err());

        let j = parse_json(r#"{"stick_mass_kg": -0.01}"#).unwrap();
        assert!(HertzStickParams::from_json(&j).is_err());
    }
}
