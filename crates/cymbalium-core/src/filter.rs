//! Zero-dependency `f64` IIR filters for Cymbalium stochastic noise coloration and shimmer.
//!
//! Includes:
//! - Direct Form II Transposed second-order sections (`BiquadSection` / `SosFilter`)
//! - Exact analog-prototype bilinear Butterworth bandpass design (`butter_bandpass_sos`)
//!   matching `scipy.signal.butter(order, [lo/nyq, hi/nyq], btype='bandpass', output='sos')`
//! - 3-pole Paul Kellet pink-noise IIR filter (`PinkIirFilter`) matching `stochastic.py`
//! - Streaming unit-RMS 3-band Butterworth noise colorizer (`ColoredNoiseFilter`)

use std::f64::consts::PI;

use crate::error::{CymbaliumError, Result};

/// Minimal complex `f64` helper for filter pole synthesis (zero external crates).
#[derive(Debug, Clone, Copy)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn sqrt(self) -> Self {
        let r = self.norm_sq().sqrt();
        let re = (0.5 * (r + self.re)).max(0.0).sqrt();
        let im_mag = (0.5 * (r - self.re)).max(0.0).sqrt();
        let im = if self.im < 0.0 { -im_mag } else { im_mag };
        Self::new(re, im)
    }
}

/// Direct Form II Transposed biquad (`a0 = 1.0` normalized).
#[derive(Debug, Clone)]
pub struct BiquadSection {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
    s1: f64,
    s2: f64,
}

impl BiquadSection {
    pub fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            s1: 0.0,
            s2: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }
}

/// Cascade of normalized second-order sections.
#[derive(Debug, Clone)]
pub struct SosFilter {
    sections: Vec<BiquadSection>,
}

impl SosFilter {
    pub fn new(sections: Vec<BiquadSection>) -> Self {
        Self { sections }
    }

    #[inline]
    pub fn process(&mut self, mut x: f64) -> f64 {
        for sec in &mut self.sections {
            x = sec.process(x);
        }
        x
    }

    pub fn reset(&mut self) {
        for sec in &mut self.sections {
            sec.reset();
        }
    }

    pub fn sections(&self) -> &[BiquadSection] {
        &self.sections
    }

    /// Compute the exact steady-state white-noise RMS gain `sqrt(sum_n h[n]^2)` of this stable IIR.
    pub fn white_noise_rms_gain(&self, max_len: usize) -> f64 {
        let mut probe = self.clone();
        probe.reset();
        let mut energy = 0.0_f64;
        for n in 0..max_len {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let y = probe.process(x);
            energy += y * y;
            if n > 256 && y * y < 1e-24 * energy {
                break;
            }
        }
        energy.sqrt().max(1e-12)
    }
}

/// Design a digital Butterworth bandpass filter of prototype `order` (produces `order` biquads,
/// total pole order `2 * order`) using the exact pre-warped bilinear transform.
///
/// Matches `scipy.signal.butter(order, [low_hz/nyq, high_hz/nyq], btype='bandpass', output='sos')`.
pub fn butter_bandpass_sos(
    order: usize,
    low_hz: f64,
    high_hz: f64,
    sample_rate: f64,
) -> Result<SosFilter> {
    if order == 0 || order > 8 {
        return Err(CymbaliumError::InvalidParameter(format!(
            "butterworth order must be in 1..=8, got {order}"
        )));
    }
    let nyq = 0.5 * sample_rate;
    if !low_hz.is_finite()
        || !high_hz.is_finite()
        || !sample_rate.is_finite()
        || low_hz <= 0.0
        || high_hz <= low_hz
        || high_hz >= nyq
    {
        return Err(CymbaliumError::InvalidParameter(format!(
            "invalid bandpass frequencies [{low_hz}, {high_hz}] Hz for sr={sample_rate}"
        )));
    }

    // 1. Pre-warp digital critical frequencies to analog (fs_analog = 2.0 convention)
    let w_lo = 2.0 * (PI * low_hz / sample_rate).tan();
    let w_hi = 2.0 * (PI * high_hz / sample_rate).tan();
    let bw = w_hi - w_lo;
    let w0_sq = w_lo * w_hi;

    // 2. Analog Butterworth prototype poles -> bandpass analog poles
    //    For k = 0..order, prototype pole p_k = -sin((2k+1)*pi/(2N)) + i*cos((2k+1)*pi/(2N)).
    //    Take upper-half-plane poles (and real pole if order is odd) so conjugate pairs stay grouped.
    let mut bp_poles: Vec<C64> = Vec::with_capacity(2 * order);
    for k in 0..order {
        let theta = ((2 * k + 1) as f64) * PI / ((2 * order) as f64);
        let pk = C64::new(-theta.sin(), theta.cos());
        let half_pbw = pk.scale(0.5 * bw);
        let disc = half_pbw.mul(half_pbw).sub(C64::new(w0_sq, 0.0)).sqrt();
        bp_poles.push(half_pbw.add(disc));
        bp_poles.push(half_pbw.sub(disc));
    }

    // 3. Bilinear transform z_j = (2 + s_j) / (2 - s_j) and exact digital gain
    let two = C64::new(2.0, 0.0);
    let mut denom_prod = C64::new(1.0, 0.0);
    let mut z_poles: Vec<C64> = Vec::with_capacity(bp_poles.len());
    for &sp in &bp_poles {
        let two_minus_s = two.sub(sp);
        denom_prod = denom_prod.mul(two_minus_s);
        z_poles.push(two.add(sp).div(two_minus_s));
    }
    // Overall digital gain k_d = (bw^N * 2^N) / prod_j (2 - s_j) (strictly real positive)
    let k_digital = (bw * 2.0).powi(order as i32) / denom_prod.re;

    // 4. Pair conjugate poles into real second-order denominators, each paired with (z-1)(z+1) = 1 - z^-2
    let mut used = vec![false; z_poles.len()];
    let mut sections: Vec<BiquadSection> = Vec::with_capacity(order);

    for i in 0..z_poles.len() {
        if used[i] {
            continue;
        }
        let p1 = z_poles[i];
        used[i] = true;

        // Find best matching conjugate partner (or closest real partner if im ~ 0)
        let mut best_j = None;
        let mut best_dist = f64::INFINITY;
        for j in (i + 1)..z_poles.len() {
            if used[j] {
                continue;
            }
            let target = C64::new(p1.re, -p1.im);
            let dist = z_poles[j].sub(target).norm_sq();
            if dist < best_dist {
                best_dist = dist;
                best_j = Some(j);
            }
        }
        let j = best_j.ok_or_else(|| {
            CymbaliumError::InvalidParameter("failed to pair Butterworth bandpass poles".into())
        })?;
        used[j] = true;
        let p2 = z_poles[j];

        // (1 - p1*z^-1)(1 - p2*z^-1) = 1 - (p1+p2)*z^-1 + (p1*p2)*z^-2
        let a1 = -(p1.re + p2.re);
        let a2 = p1.mul(p2).re;

        // Numerator: (1 - z^-2) with overall gain distributed on the first section
        let g = if sections.is_empty() { k_digital } else { 1.0 };
        sections.push(BiquadSection::new(g, 0.0, -g, a1, a2));
    }

    Ok(SosFilter::new(sections))
}

/// Design a digital Butterworth high-pass filter of order `order` (`1..=8`) via exact
/// pre-warped bilinear transform, matching `scipy.signal.butter(order, fc/nyq, btype='highpass', output='sos')`.
pub fn butter_highpass_sos(order: usize, cutoff_hz: f64, sample_rate: f64) -> Result<SosFilter> {
    if order == 0 || order > 8 {
        return Err(CymbaliumError::InvalidParameter(format!(
            "butterworth order must be in 1..=8, got {order}"
        )));
    }
    let nyq = 0.5 * sample_rate;
    if !cutoff_hz.is_finite() || !sample_rate.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= nyq {
        return Err(CymbaliumError::InvalidParameter(format!(
            "invalid highpass cutoff {cutoff_hz} Hz for sr={sample_rate}"
        )));
    }

    let wc = 2.0 * (PI * cutoff_hz / sample_rate).tan();
    let two = C64::new(2.0, 0.0);

    // Analog highpass poles: s_k = wc / p_k where p_k are unit-circle LHP Butterworth poles.
    // Since |p_k| == 1, 1/p_k = conj(p_k), so s_k = wc * p_k!
    let mut z_poles: Vec<C64> = Vec::with_capacity(order);
    let mut denom_prod = C64::new(1.0, 0.0);
    for k in 0..order {
        let theta = ((2 * k + 1) as f64) * PI / ((2 * order) as f64);
        let sk = C64::new(-wc * theta.sin(), wc * theta.cos());
        let two_minus_s = two.sub(sk);
        denom_prod = denom_prod.mul(two_minus_s);
        z_poles.push(two.add(sk).div(two_minus_s));
    }
    // H(s) = s^N / prod(s - s_k) -> H(z) = (2^N / prod(2 - s_k)) * (z - 1)^N / prod(z - z_k)
    let k_digital = 2.0_f64.powi(order as i32) / denom_prod.re;

    let mut used = vec![false; order];
    let mut sections = Vec::with_capacity(order.div_ceil(2));

    for i in 0..order {
        if used[i] {
            continue;
        }
        let p1 = z_poles[i];
        used[i] = true;
        if p1.im.abs() < 1e-12 {
            // Single real pole -> 1st-order section with numerator (1 - z^-1)
            let g = if sections.is_empty() { k_digital } else { 1.0 };
            sections.push(BiquadSection::new(g, -g, 0.0, -p1.re, 0.0));
        } else {
            let mut best_j = None;
            let mut best_dist = f64::INFINITY;
            for j in (i + 1)..order {
                if used[j] {
                    continue;
                }
                let target = C64::new(p1.re, -p1.im);
                let dist = z_poles[j].sub(target).norm_sq();
                if dist < best_dist {
                    best_dist = dist;
                    best_j = Some(j);
                }
            }
            let j = best_j.ok_or_else(|| {
                CymbaliumError::InvalidParameter("failed to pair Butterworth highpass poles".into())
            })?;
            used[j] = true;
            let p2 = z_poles[j];
            let a1 = -(p1.re + p2.re);
            let a2 = p1.mul(p2).re;
            // Numerator: (1 - z^-1)^2 = 1 - 2*z^-1 + z^-2
            let g = if sections.is_empty() { k_digital } else { 1.0 };
            sections.push(BiquadSection::new(g, -2.0 * g, g, a1, a2));
        }
    }

    Ok(SosFilter::new(sections))
}

/// Design a digital Butterworth low-pass filter of order `order` (`1..=8`) via exact
/// pre-warped bilinear transform.
pub fn butter_lowpass_sos(order: usize, cutoff_hz: f64, sample_rate: f64) -> Result<SosFilter> {
    if order == 0 || order > 8 {
        return Err(CymbaliumError::InvalidParameter(format!(
            "butterworth order must be in 1..=8, got {order}"
        )));
    }
    let nyq = 0.5 * sample_rate;
    if !cutoff_hz.is_finite() || !sample_rate.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= nyq {
        return Err(CymbaliumError::InvalidParameter(format!(
            "invalid lowpass cutoff {cutoff_hz} Hz for sr={sample_rate}"
        )));
    }

    let wc = 2.0 * (PI * cutoff_hz / sample_rate).tan();
    let two = C64::new(2.0, 0.0);

    let mut z_poles: Vec<C64> = Vec::with_capacity(order);
    let mut denom_prod = C64::new(1.0, 0.0);
    for k in 0..order {
        let theta = ((2 * k + 1) as f64) * PI / ((2 * order) as f64);
        let sk = C64::new(-wc * theta.sin(), wc * theta.cos());
        let two_minus_s = two.sub(sk);
        denom_prod = denom_prod.mul(two_minus_s);
        z_poles.push(two.add(sk).div(two_minus_s));
    }
    // H(s) = wc^N / prod(s - s_k) -> H(z) = (wc^N / prod(2 - s_k)) * (z + 1)^N / prod(z - z_k)
    let k_digital = wc.powi(order as i32) / denom_prod.re;

    let mut used = vec![false; order];
    let mut sections = Vec::with_capacity(order.div_ceil(2));

    for i in 0..order {
        if used[i] {
            continue;
        }
        let p1 = z_poles[i];
        used[i] = true;
        if p1.im.abs() < 1e-12 {
            let g = if sections.is_empty() { k_digital } else { 1.0 };
            sections.push(BiquadSection::new(g, g, 0.0, -p1.re, 0.0));
        } else {
            let mut best_j = None;
            let mut best_dist = f64::INFINITY;
            for j in (i + 1)..order {
                if used[j] {
                    continue;
                }
                let target = C64::new(p1.re, -p1.im);
                let dist = z_poles[j].sub(target).norm_sq();
                if dist < best_dist {
                    best_dist = dist;
                    best_j = Some(j);
                }
            }
            let j = best_j.ok_or_else(|| {
                CymbaliumError::InvalidParameter("failed to pair Butterworth lowpass poles".into())
            })?;
            used[j] = true;
            let p2 = z_poles[j];
            let a1 = -(p1.re + p2.re);
            let a2 = p1.mul(p2).re;
            let g = if sections.is_empty() { k_digital } else { 1.0 };
            sections.push(BiquadSection::new(g, 2.0 * g, g, a1, a2));
        }
    }

    Ok(SosFilter::new(sections))
}

/// Modified Bessel function of the first kind `I_0(x)` for Kaiser window design.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x = 0.5 * x;
    for k in 1..=25 {
        let r = half_x / (k as f64);
        term *= r * r;
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Streaming anti-aliased integer decimator (`factor = 1, 2, 4, ...`) using a
/// Kaiser-windowed sinc FIR low-pass filter (`beta = 7.0`, > 72 dB stopband rejection).
///
/// Strictly block-size invariant: pushing `factor` oversampled inputs returns 1 output sample.
#[derive(Debug, Clone)]
pub struct StreamingDecimator {
    factor: usize,
    taps: Vec<f64>,
    ring: Vec<f64>,
    head: usize,
}

impl StreamingDecimator {
    pub fn new(factor: usize) -> Result<Self> {
        if !(1..=8).contains(&factor) {
            return Err(CymbaliumError::InvalidParameter(format!(
                "decimation factor must be in 1..=8, got {factor}"
            )));
        }
        if factor == 1 {
            return Ok(Self {
                factor: 1,
                taps: vec![1.0],
                ring: vec![0.0],
                head: 0,
            });
        }
        let half_len = 12 * factor;
        let n_taps = 2 * half_len + 1;
        let fc = 0.45 / (factor as f64); // cycles per oversampled sample (< 0.5/factor)
        let beta = 7.0_f64;
        let inv_i0 = 1.0 / bessel_i0(beta);

        let mut taps = Vec::with_capacity(n_taps);
        let mut sum = 0.0_f64;
        for i in 0..n_taps {
            let m = (i as f64) - (half_len as f64);
            let sinc = if m.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * m).sin() / (PI * m)
            };
            let u = m / (half_len as f64);
            let w = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) * inv_i0;
            let h = sinc * w;
            taps.push(h);
            sum += h;
        }
        for h in &mut taps {
            *h /= sum;
        }
        Ok(Self {
            factor,
            ring: vec![0.0; n_taps],
            taps,
            head: 0,
        })
    }

    pub fn factor(&self) -> usize {
        self.factor
    }

    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.head = 0;
    }

    /// Push one oversampled sample into the delay line.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.ring[self.head] = x;
        self.head = (self.head + 1) % self.ring.len();
    }

    /// Push `factor` oversampled samples and compute the single anti-aliased output sample.
    #[inline]
    pub fn decimate_step(&mut self, oversampled: &[f64]) -> f64 {
        if self.factor == 1 {
            return oversampled[0];
        }
        for &x in oversampled.iter().take(self.factor) {
            self.push(x);
        }
        let n = self.taps.len();
        let mut acc = 0.0_f64;
        let mut idx = if self.head == 0 { n - 1 } else { self.head - 1 };
        for &h in &self.taps {
            acc += h * self.ring[idx];
            idx = if idx == 0 { n - 1 } else { idx - 1 };
        }
        acc
    }
}

/// Offline Kaiser-windowed sinc resampler from `src_sr` to `dst_sr` (zero external deps).
pub fn resample_sinc_mono(samples: &[f64], src_sr: u32, dst_sr: u32) -> Result<Vec<f64>> {
    if src_sr == 0 || dst_sr == 0 {
        return Err(CymbaliumError::InvalidParameter(
            "sample rates must be > 0 for resampling".into(),
        ));
    }
    if samples.is_empty() || src_sr == dst_sr {
        return Ok(samples.to_vec());
    }
    let ratio = (dst_sr as f64) / (src_sr as f64);
    let out_len = ((samples.len() as f64) * ratio).round_ties_even().max(1.0) as usize;
    let cutoff = ratio.min(1.0) * 0.94;
    let half_width = 16usize;
    let beta = 6.5_f64;
    let inv_i0 = 1.0 / bessel_i0(beta);
    let src_len = samples.len() as isize;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for k in -(half_width as isize)..=(half_width as isize) {
            let idx = center + k;
            if idx < 0 || idx >= src_len {
                continue;
            }
            let d = src_pos - (idx as f64);
            let u = d / (half_width as f64);
            if u.abs() >= 1.0 {
                continue;
            }
            let arg = PI * cutoff * d;
            let sinc = if arg.abs() < 1e-12 {
                cutoff
            } else {
                cutoff * arg.sin() / arg
            };
            let win = bessel_i0(beta * (1.0 - u * u).sqrt()) * inv_i0;
            let coeff = sinc * win;
            acc += samples[idx as usize] * coeff;
            w_sum += coeff;
        }
        out.push(if w_sum.abs() > 1e-12 {
            acc / w_sum
        } else {
            0.0
        });
    }
    Ok(out)
}

/// 3-pole Paul Kellet pink-noise IIR filter matching `cymbal_lab.stochastic._generate_colored_noise`.
#[derive(Debug, Clone)]
pub struct PinkIirFilter {
    x_hist: [f64; 3],
    y_hist: [f64; 3],
    norm_scale: f64,
}

impl PinkIirFilter {
    const B: [f64; 4] = [0.049922035, -0.095993537, 0.050612699, -0.004408786];
    const A: [f64; 3] = [-2.494956002, 2.017265875, -0.522189400];

    pub fn new() -> Self {
        let mut f = Self {
            x_hist: [0.0; 3],
            y_hist: [0.0; 3],
            norm_scale: 1.0,
        };
        // Compute exact impulse-response RMS gain so unit-variance white input -> unit-RMS pink output
        let mut energy = 0.0_f64;
        for n in 0..8192 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let y = f.step_raw(x);
            energy += y * y;
            if n > 256 && y * y < 1e-24 * energy {
                break;
            }
        }
        f.reset();
        f.norm_scale = 1.0 / energy.sqrt().max(1e-12);
        f
    }

    #[inline]
    fn step_raw(&mut self, x: f64) -> f64 {
        let y = Self::B[0] * x
            + Self::B[1] * self.x_hist[0]
            + Self::B[2] * self.x_hist[1]
            + Self::B[3] * self.x_hist[2]
            - Self::A[0] * self.y_hist[0]
            - Self::A[1] * self.y_hist[1]
            - Self::A[2] * self.y_hist[2];
        self.x_hist[2] = self.x_hist[1];
        self.x_hist[1] = self.x_hist[0];
        self.x_hist[0] = x;
        self.y_hist[2] = self.y_hist[1];
        self.y_hist[1] = self.y_hist[0];
        self.y_hist[0] = y;
        y
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.step_raw(x) * self.norm_scale
    }

    pub fn reset(&mut self) {
        self.x_hist = [0.0; 3];
        self.y_hist = [0.0; 3];
    }
}

impl Default for PinkIirFilter {
    fn default() -> Self {
        Self::new()
    }
}

/// 3-band Butterworth bandpass noise colorizer (`[220..1000]`, `[1000..4000]`, `[4000..16500]` Hz)
/// with per-band unit-RMS normalization and overall unit-RMS output scaling.
#[derive(Debug, Clone)]
pub struct ThreeBandNoiseFilter {
    bands: Vec<(SosFilter, f64)>,
    overall_scale: f64,
}

impl ThreeBandNoiseFilter {
    pub fn new(sample_rate: f64, band_gains: [f64; 3]) -> Result<Self> {
        let nyq = 0.5 * sample_rate;
        let ranges = [
            (220.0_f64, 1000.0_f64, band_gains[0]),
            (1000.0_f64, 4000.0_f64, band_gains[1]),
            (4000.0_f64, 16500.0_f64.min(nyq * 0.94), band_gains[2]),
        ];

        let mut bands = Vec::new();
        for (lo, hi, g) in ranges {
            if g <= 1e-6 || lo >= hi || hi >= nyq {
                continue;
            }
            let sos = butter_bandpass_sos(2, lo, hi, sample_rate)?;
            let rms = sos.white_noise_rms_gain(4096);
            bands.push((sos, g / rms));
        }

        // Exact overall RMS gain for white input through parallel sum of normalized bands
        let overall_rms = if bands.is_empty() {
            1.0
        } else {
            let mut probes: Vec<(SosFilter, f64)> = bands.clone();
            let mut energy = 0.0_f64;
            for n in 0..4096 {
                let x = if n == 0 { 1.0 } else { 0.0 };
                let mut y = 0.0;
                for (sos, w) in &mut probes {
                    y += sos.process(x) * *w;
                }
                energy += y * y;
                if n > 256 && y * y < 1e-24 * energy {
                    break;
                }
            }
            energy.sqrt().max(1e-12)
        };

        Ok(Self {
            bands,
            overall_scale: 1.0 / overall_rms,
        })
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        if self.bands.is_empty() {
            return x;
        }
        let mut acc = 0.0_f64;
        for (sos, w) in &mut self.bands {
            acc += sos.process(x) * *w;
        }
        acc * self.overall_scale
    }

    pub fn reset(&mut self) {
        for (sos, _) in &mut self.bands {
            sos.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prng::Xoshiro256PlusPlus;

    #[test]
    fn butter_bandpass_passes_center_and_attenuates_dc_and_nyquist() {
        let sr = 48_000.0;
        let sos = butter_bandpass_sos(3, 4800.0, 16_000.0, sr).unwrap();
        assert_eq!(sos.sections().len(), 3);

        // Measure steady-state gain at DC (100 Hz), center (~9 kHz), and near-Nyquist (22.5 kHz)
        let measure_gain = |freq_hz: f64| -> f64 {
            let mut f = sos.clone();
            let n = 4096;
            let mut sq = 0.0;
            for i in 0..n {
                let x = (2.0 * PI * freq_hz * (i as f64) / sr).sin();
                let y = f.process(x);
                if i >= n / 2 {
                    sq += y * y;
                }
            }
            (2.0 * sq / ((n / 2) as f64)).sqrt()
        };

        let g_lo = measure_gain(500.0);
        let g_mid = measure_gain(9000.0);
        let g_hi = measure_gain(22_500.0);
        assert!((g_mid - 1.0).abs() < 0.02, "passband gain={g_mid}");
        assert!(g_lo < 0.01, "low stopband gain={g_lo}");
        assert!(g_hi < 0.05, "high stopband gain={g_hi}");
    }

    #[test]
    fn pink_and_three_band_filters_produce_unit_rms_output() {
        let mut rng = Xoshiro256PlusPlus::from_seed(77);
        let mut pink = PinkIirFilter::new();
        let mut band3 = ThreeBandNoiseFilter::new(48_000.0, [0.12, 0.35, 1.0]).unwrap();
        let n = 48_000;
        let mut p_sq = 0.0;
        let mut b_sq = 0.0;
        for _ in 0..n {
            let x = rng.next_normal_f64();
            let yp = pink.process(x);
            let yb = band3.process(x);
            p_sq += yp * yp;
            b_sq += yb * yb;
        }
        let p_rms = (p_sq / (n as f64)).sqrt();
        let b_rms = (b_sq / (n as f64)).sqrt();
        assert!((p_rms - 1.0).abs() < 0.06, "pink rms={p_rms}");
        assert!((b_rms - 1.0).abs() < 0.06, "3-band rms={b_rms}");
    }
}
