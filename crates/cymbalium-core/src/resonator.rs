//! Stateful `f64` scalar linear second-order modal resonator engine (CY6a reference).
//!
//! Each active mode `k` obeys:
//!     q_k''(t) + 2*sigma_k*q_k'(t) + omega_{0,k}^2 * q_k(t) = u_k(t)
//!
//! Transformed into the exact first-order complex state:
//!     z_k(t) = q_k'(t) + (sigma_k - i*omega_{d,k}) * q_k(t),
//!     p_k    = -sigma_k - i*omega_{d,k},
//!     a_k    = exp(p_k * dt),
//!     b_k    = (a_k - 1) / p_k.
//!
//! At every sample `n` (strictly independent of host block/buffer splitting):
//!     z_k[n+1] = a_k * z_k[n] + b_k * u_k[n],
//!     y[n]     = output_gain * sum_k Re(gamma_k * z_k[n+1]),
//! where `gamma_k = R_k * (1 - i * sigma_k / omega_{d,k}) * exp(i * theta_{0,k})`.

use std::f64::consts::PI;

use crate::error::{CymbaliumError, Result};
use crate::mode_bank::ModeBank;
use crate::strike::{generate_strike_force, StrikeEvent};

/// Configuration for `LinearModalEngine`.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub sample_rate: u32,
    /// Optional override for `output_gain`; defaults to the mode bank's manifest gain.
    pub output_gain_override: Option<f64>,
    /// Optional override for unidirectional contact time base [ms].
    pub contact_time_ms_override: Option<f64>,
    /// Whether to apply zone radius/hardness/bell-trim adaptation from the manifest.
    pub adapt_zones: bool,
}

impl EngineConfig {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            output_gain_override: None,
            contact_time_ms_override: None,
            adapt_zones: false,
        }
    }
}

/// Active strike force pulse queued inside the stateful engine.
#[derive(Debug, Clone)]
struct ActivePulse {
    start_sample: u64,
    pulse: Vec<f64>,
    /// Pre-multiplied `(b_re * modal_drive, b_im * modal_drive)` per active mode.
    bd_re: Vec<f64>,
    bd_im: Vec<f64>,
}

/// Stateful `f64` scalar linear modal cymbal synthesizer.
///
/// Designed for exact numerical agreement with Python `ModalResonatorBank` (`f64`),
/// strict sample-rate Nyquist safety, and exact block-size invariance.
#[derive(Debug, Clone)]
pub struct LinearModalEngine {
    bank: ModeBank,
    sample_rate: u32,
    output_gain: f64,
    contact_time_ms_base: f64,
    adapt_zones: bool,

    /// Indices of modes strictly below `0.495 * sample_rate` (anti-aliasing guard).
    active_indices: Vec<usize>,
    muted_above_nyquist: usize,

    // Exact ZOH complex coefficients for active modes (SoA layout ready for CY6d SIMD!)
    a_re: Vec<f64>,
    a_im: Vec<f64>,
    b_re: Vec<f64>,
    b_im: Vec<f64>,
    gam_re: Vec<f64>,
    gam_im: Vec<f64>,
    omega_0: Vec<f64>,
    omega_d: Vec<f64>,
    sigma: Vec<f64>,

    // Mutable continuous vibration state
    z_re: Vec<f64>,
    z_im: Vec<f64>,
    sample_clock: u64,
    queued_pulses: Vec<ActivePulse>,
}

impl LinearModalEngine {
    /// Create a stateful engine for `bank` at the requested `sample_rate`.
    ///
    /// Sample-rate contract:
    /// - `sample_rate` must be in `[8_000, 384_000]`.
    /// - Any mode with `f_k >= 0.495 * sample_rate` is deterministically muted (never aliased).
    pub fn new(bank: ModeBank, config: EngineConfig) -> Result<Self> {
        if !(8_000..=384_000).contains(&config.sample_rate) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "sample_rate {} outside supported range 8000..=384000",
                config.sample_rate
            )));
        }
        bank.validate()?;

        let output_gain = config
            .output_gain_override
            .unwrap_or(bank.manifest.normalization.output_gain);
        if !output_gain.is_finite() || output_gain <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "output_gain must be finite and > 0, got {output_gain}"
            )));
        }

        let contact_time_ms_base = config
            .contact_time_ms_override
            .unwrap_or(bank.manifest.normalization.default_contact_time_ms);
        if !contact_time_ms_base.is_finite() || contact_time_ms_base <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "contact_time_ms_base must be finite and > 0, got {contact_time_ms_base}"
            )));
        }

        let dt = 1.0 / (config.sample_rate as f64);
        let nyquist_guard = 0.495 * (config.sample_rate as f64);
        let total_modes = bank.mode_count();

        let mut active_indices = Vec::with_capacity(total_modes);
        let mut muted_above_nyquist = 0usize;

        let mut a_re = Vec::with_capacity(total_modes);
        let mut a_im = Vec::with_capacity(total_modes);
        let mut b_re = Vec::with_capacity(total_modes);
        let mut b_im = Vec::with_capacity(total_modes);
        let mut gam_re = Vec::with_capacity(total_modes);
        let mut gam_im = Vec::with_capacity(total_modes);
        let mut omega_0_vec = Vec::with_capacity(total_modes);
        let mut omega_d_vec = Vec::with_capacity(total_modes);
        let mut sigma_vec = Vec::with_capacity(total_modes);

        for k in 0..total_modes {
            let f = bank.frequencies_hz[k];
            if f >= nyquist_guard {
                muted_above_nyquist += 1;
                continue;
            }
            let s = bank.decay_rates[k];
            let w0 = 2.0 * PI * f;
            let wd = (w0 * w0 - s * s).sqrt();
            // p = -s - i*wd
            let p_re = -s;
            let p_im = -wd;

            // a = exp(p * dt) = exp(-s * dt) * (cos(wd*dt) - i*sin(wd*dt))
            let r_exp = (-s * dt).exp();
            let ang = wd * dt;
            let ar = r_exp * ang.cos();
            let ai = -r_exp * ang.sin();

            // b = (a - 1) / p
            let num_re = ar - 1.0;
            let num_im = ai;
            let denom = p_re * p_re + p_im * p_im;
            let br = (num_re * p_re + num_im * p_im) / denom;
            let bi = (num_im * p_re - num_re * p_im) / denom;

            // gamma = R_k * (1 - i * s / wd) * exp(i * phase_k)
            let rw = bank.radiation_weights[k];
            let ph = bank.initial_phases[k];
            let g0_re = rw;
            let g0_im = -rw * (s / wd);
            let c_ph = ph.cos();
            let s_ph = ph.sin();
            let gr = g0_re * c_ph - g0_im * s_ph;
            let gi = g0_re * s_ph + g0_im * c_ph;

            active_indices.push(k);
            a_re.push(ar);
            a_im.push(ai);
            b_re.push(br);
            b_im.push(bi);
            gam_re.push(gr);
            gam_im.push(gi);
            omega_0_vec.push(w0);
            omega_d_vec.push(wd);
            sigma_vec.push(s);
        }

        let m_act = active_indices.len();
        Ok(Self {
            bank,
            sample_rate: config.sample_rate,
            output_gain,
            contact_time_ms_base,
            adapt_zones: config.adapt_zones,
            active_indices,
            muted_above_nyquist,
            a_re,
            a_im,
            b_re,
            b_im,
            gam_re,
            gam_im,
            omega_0: omega_0_vec,
            omega_d: omega_d_vec,
            sigma: sigma_vec,
            z_re: vec![0.0_f64; m_act],
            z_im: vec![0.0_f64; m_act],
            sample_clock: 0,
            queued_pulses: Vec::new(),
        })
    }

    pub fn bank(&self) -> &ModeBank {
        &self.bank
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn active_mode_count(&self) -> usize {
        self.active_indices.len()
    }

    pub fn muted_above_nyquist(&self) -> usize {
        self.muted_above_nyquist
    }

    pub fn sample_clock(&self) -> u64 {
        self.sample_clock
    }

    /// Reset all modal states, sample clock, and queued pulses to exact rest.
    pub fn reset(&mut self) {
        self.z_re.fill(0.0);
        self.z_im.fill(0.0);
        self.sample_clock = 0;
        self.queued_pulses.clear();
    }

    /// Instantaneous total mechanical energy `sum_k 0.5*(q_dot^2 + omega_0^2*q^2)`.
    pub fn total_mechanical_energy(&self) -> f64 {
        let mut total = 0.0_f64;
        for k in 0..self.z_re.len() {
            let v = self.z_re[k] + (self.sigma[k] / self.omega_d[k]) * self.z_im[k];
            let q = -self.z_im[k] / self.omega_d[k];
            let w0q = self.omega_0[k] * q;
            total += 0.5 * (v * v + w0q * w0q);
        }
        total
    }

    /// Schedule a strike event on the engine's sample timeline (`ev.time_s * sample_rate`).
    pub fn schedule_strike(&mut self, event: &StrikeEvent) -> Result<()> {
        event.validate()?;
        if event.velocity <= 0.0 {
            return Ok(());
        }

        let ev = if self.adapt_zones {
            event.adapt_to_contract(&self.bank.manifest.normalization)
        } else {
            event.clone()
        };

        let start_sample = (ev.time_s * (self.sample_rate as f64)).round_ties_even() as u64;
        let pulse = generate_strike_force(&ev, self.sample_rate, self.contact_time_ms_base);
        if pulse.is_empty() {
            return Ok(());
        }

        let spatial_full = self.bank.spatial_response(ev.radius_norm, ev.angle_rad);
        let m_act = self.active_indices.len();
        let mut bd_re = Vec::with_capacity(m_act);
        let mut bd_im = Vec::with_capacity(m_act);
        for (i, &orig_k) in self.active_indices.iter().enumerate() {
            let drv = spatial_full[orig_k] * self.bank.excitation_gains[orig_k];
            bd_re.push(self.b_re[i] * drv);
            bd_im.push(self.b_im[i] * drv);
        }

        self.queued_pulses.push(ActivePulse {
            start_sample,
            pulse,
            bd_re,
            bd_im,
        });
        Ok(())
    }

    /// Schedule a batch of strike events.
    pub fn schedule_strikes(&mut self, events: &[StrikeEvent]) -> Result<()> {
        for ev in events {
            self.schedule_strike(ev)?;
        }
        Ok(())
    }

    /// Render the next `out.len()` samples into `out`, preserving state across calls.
    ///
    /// Strict block-size invariance: rendering `N` samples in one call produces
    /// bit-for-bit identical output to rendering `N` samples across any partition
    /// of arbitrary block sizes (e.g., 1, 37, 64, 128, 513, 4096).
    pub fn render_block(&mut self, out: &mut [f64]) {
        let m = self.z_re.len();
        let gain = self.output_gain;

        for slot in out.iter_mut() {
            let n = self.sample_clock;

            // Check if any queued pulse is active at sample `n`
            let mut any_active = false;
            for p in &self.queued_pulses {
                if n >= p.start_sample && (n - p.start_sample) < p.pulse.len() as u64 {
                    any_active = true;
                    break;
                }
            }

            if !any_active {
                // Fast exact check: if completely silent, output exact 0.0
                let mut any_nonzero = false;
                for k in 0..m {
                    if self.z_re[k] != 0.0 || self.z_im[k] != 0.0 {
                        any_nonzero = true;
                        break;
                    }
                }
                if !any_nonzero {
                    *slot = 0.0;
                    self.sample_clock = n + 1;
                    continue;
                }
            }

            // 1. Advance every active mode: z = a * z
            for k in 0..m {
                let zr = self.z_re[k];
                let zi = self.z_im[k];
                let ar = self.a_re[k];
                let ai = self.a_im[k];
                self.z_re[k] = ar * zr - ai * zi;
                self.z_im[k] = ar * zi + ai * zr;
            }

            // 2. Add every overlapping active strike pulse at sample `n`
            if any_active {
                for p in &self.queued_pulses {
                    if n >= p.start_sample {
                        let offset = (n - p.start_sample) as usize;
                        if offset < p.pulse.len() {
                            let f_n = p.pulse[offset];
                            if f_n != 0.0 {
                                for k in 0..m {
                                    self.z_re[k] += p.bd_re[k] * f_n;
                                    self.z_im[k] += p.bd_im[k] * f_n;
                                }
                            }
                        }
                    }
                }
            }

            // 3. Acoustic velocity sum: y[n] = gain * sum_k (gam_re*z_re - gam_im*z_im)
            let mut y = 0.0_f64;
            for k in 0..m {
                y += self.gam_re[k] * self.z_re[k] - self.gam_im[k] * self.z_im[k];
            }
            *slot = y * gain;
            self.sample_clock = n + 1;
        }

        // Prune finished pulses without changing state
        let now = self.sample_clock;
        self.queued_pulses
            .retain(|p| p.start_sample + (p.pulse.len() as u64) > now);
    }

    /// Convenience offline render of an event list into a `Vec<f64>` of length `round(duration_s * sr)`.
    pub fn render_events_offline(
        &mut self,
        events: &[StrikeEvent],
        duration_s: f64,
    ) -> Result<Vec<f64>> {
        if !duration_s.is_finite() || duration_s < 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "duration_s must be finite and >= 0, got {duration_s}"
            )));
        }
        self.reset();
        self.schedule_strikes(events)?;
        let n_samples = (duration_s * (self.sample_rate as f64)).round_ties_even() as usize;
        let mut buf = vec![0.0_f64; n_samples];
        self.render_block(&mut buf);
        Ok(buf)
    }
}
