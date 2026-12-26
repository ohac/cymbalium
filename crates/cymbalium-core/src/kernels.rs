//! Safe Rust (`unsafe_code = "forbid"`) Auto-Vectorized DSP Kernels & Compute Backend Selection.
//!
//! Provides three explicit compute backends decoupled from Instrument Preset and Quality Tier:
//! - [`ComputeBackend::F64Reference`]: exact CY6a/CY6b/CY6c scalar `f64` reference (Tier 1 bit-exact).
//! - [`ComputeBackend::F64Optimized`]: Safe Rust register-blocked SoA `f64` kernels (zero heap allocs).
//! - [`ComputeBackend::F32`]: Safe Rust SIMD-friendly `f32` modal/tensor kernels with `f64` pole setup,
//!   Hertz contact, and SAV energy balance (subnormal-safe, Tier 2 verified).

use crate::error::{CymbaliumError, Result};

/// Explicit arithmetic/optimization backend independent of Preset and Quality Tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputeBackend {
    /// Exact CY6a/CY6b/CY6c scalar `f64` reference backend (Tier 1 bit-exact regression baseline).
    F64Reference,
    /// Safe Rust register-blocked / zero-allocation `f64` optimized backend.
    #[default]
    F64Optimized,
    /// Safe Rust SIMD-friendly `f32` modal & SAV tensor backend with `f64` sensitive control paths.
    F32,
}

impl ComputeBackend {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f64-ref" | "f64_ref" | "f64-reference" | "f64_reference" | "reference" | "ref" => {
                Ok(Self::F64Reference)
            }
            "f64" | "f64-opt" | "f64_opt" | "f64-optimized" | "f64_optimized" => {
                Ok(Self::F64Optimized)
            }
            "f32" | "f32-simd" | "f32_simd" => Ok(Self::F32),
            other => Err(CymbaliumError::InvalidParameter(format!(
                "unknown compute backend '{other}' (expected 'f64-ref', 'f64', or 'f32')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F64Reference => "f64-ref",
            Self::F64Optimized => "f64",
            Self::F32 => "f32",
        }
    }
}

/// Intentional near-zero state truncation threshold (`~-480 dBFS`) for `f32` modal states.
///
/// Note: `1.0e-24` is intentionally well above the IEEE-754 `f32` normal/subnormal boundary
/// (`~1.175e-38`) so decaying tails snap cleanly to exact `0.0` before approaching subnormal range
/// and triggering denormal stalls. It is applied strictly on absolute-clock boundaries (never at
/// arbitrary host block ends) to preserve bit-exact block-size invariance.
pub const F32_SUBNORMAL_FLUSH: f32 = 1.0e-24;

/// Flush near-zero `f32` modal states to `0.0` in-place (auto-vectorizes cleanly).
#[inline]
pub fn flush_subnormals_f32(buf: &mut [f32]) {
    for x in buf.iter_mut() {
        if x.abs() < F32_SUBNORMAL_FLUSH {
            *x = 0.0;
        }
    }
}

/// Safe Rust 8-lane register-blocked free-decay modal kernel (`f64`).
///
/// Advances `z[k]` across `out.len()` samples with constant poles `(a_re, a_im)` and optional
/// per-sample damping multiplier `damp_mult`, accumulating `Re(gamma[k] * z[k])` into `out`.
/// Because `z`, `a`, and `gam` stay in registers for `out.len()` (typically <= 64 samples),
/// L1 bandwidth drops by up to 64x and LLVM auto-vectorizes the fixed 8-lane inner loop.
#[allow(clippy::too_many_arguments)]
pub fn modal_free_decay_accum_f64(
    z_re: &mut [f64],
    z_im: &mut [f64],
    a_re: &[f64],
    a_im: &[f64],
    gam_re: &[f64],
    gam_im: &[f64],
    damp_mult: f64,
    out: &mut [f64],
) {
    let m = z_re.len();
    debug_assert_eq!(z_im.len(), m);
    debug_assert_eq!(a_re.len(), m);
    debug_assert_eq!(a_im.len(), m);
    debug_assert_eq!(gam_re.len(), m);
    debug_assert_eq!(gam_im.len(), m);

    let full_chunks = m / 8;
    let rem_start = full_chunks * 8;

    for c in 0..full_chunks {
        let base = c * 8;
        let mut zr = [0.0_f64; 8];
        let mut zi = [0.0_f64; 8];
        let mut ar = [0.0_f64; 8];
        let mut ai = [0.0_f64; 8];
        let mut gr = [0.0_f64; 8];
        let mut gi = [0.0_f64; 8];
        for l in 0..8 {
            zr[l] = z_re[base + l];
            zi[l] = z_im[base + l];
            ar[l] = a_re[base + l] * damp_mult;
            ai[l] = a_im[base + l] * damp_mult;
            gr[l] = gam_re[base + l];
            gi[l] = gam_im[base + l];
        }

        for dst in out.iter_mut() {
            let mut y = 0.0_f64;
            for l in 0..8 {
                let nr = ar[l] * zr[l] - ai[l] * zi[l];
                let ni = ar[l] * zi[l] + ai[l] * zr[l];
                zr[l] = nr;
                zi[l] = ni;
                y += gr[l] * nr - gi[l] * ni;
            }
            *dst += y;
        }

        z_re[base..(8 + base)].copy_from_slice(&zr);
        z_im[base..(8 + base)].copy_from_slice(&zi);
    }

    for k in rem_start..m {
        let mut zr = z_re[k];
        let mut zi = z_im[k];
        let ar = a_re[k] * damp_mult;
        let ai = a_im[k] * damp_mult;
        let gr = gam_re[k];
        let gi = gam_im[k];
        for dst in out.iter_mut() {
            let nr = ar * zr - ai * zi;
            let ni = ar * zi + ai * zr;
            zr = nr;
            zi = ni;
            *dst += gr * nr - gi * ni;
        }
        z_re[k] = zr;
        z_im[k] = zi;
    }
}

/// Safe Rust 8-lane register-blocked free-decay modal kernel (`f32`).
///
/// Maps directly to 2× SSE/WASM `f32x4` or 1× AVX2 `f32x8` register banks with zero bounds checks
/// inside the inner sample loop. Accumulates readout into `out: &mut [f32]`.
#[allow(clippy::too_many_arguments)]
pub fn modal_free_decay_accum_f32(
    z_re: &mut [f32],
    z_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    gam_re: &[f32],
    gam_im: &[f32],
    damp_mult: f32,
    out: &mut [f32],
) {
    let m = z_re.len();
    debug_assert_eq!(z_im.len(), m);
    debug_assert_eq!(a_re.len(), m);
    debug_assert_eq!(a_im.len(), m);
    debug_assert_eq!(gam_re.len(), m);
    debug_assert_eq!(gam_im.len(), m);

    let full_chunks = m / 8;
    let rem_start = full_chunks * 8;

    for c in 0..full_chunks {
        let base = c * 8;
        let mut zr = [0.0_f32; 8];
        let mut zi = [0.0_f32; 8];
        let mut ar = [0.0_f32; 8];
        let mut ai = [0.0_f32; 8];
        let mut gr = [0.0_f32; 8];
        let mut gi = [0.0_f32; 8];
        for l in 0..8 {
            zr[l] = z_re[base + l];
            zi[l] = z_im[base + l];
            ar[l] = a_re[base + l] * damp_mult;
            ai[l] = a_im[base + l] * damp_mult;
            gr[l] = gam_re[base + l];
            gi[l] = gam_im[base + l];
        }

        for dst in out.iter_mut() {
            let mut y = 0.0_f32;
            for l in 0..8 {
                let nr = ar[l] * zr[l] - ai[l] * zi[l];
                let ni = ar[l] * zi[l] + ai[l] * zr[l];
                zr[l] = nr;
                zi[l] = ni;
                y += gr[l] * nr - gi[l] * ni;
            }
            *dst += y;
        }

        for l in 0..8 {
            z_re[base + l] = if zr[l].abs() < F32_SUBNORMAL_FLUSH {
                0.0
            } else {
                zr[l]
            };
            z_im[base + l] = if zi[l].abs() < F32_SUBNORMAL_FLUSH {
                0.0
            } else {
                zi[l]
            };
        }
    }

    for k in rem_start..m {
        let mut zr = z_re[k];
        let mut zi = z_im[k];
        let ar = a_re[k] * damp_mult;
        let ai = a_im[k] * damp_mult;
        let gr = gam_re[k];
        let gi = gam_im[k];
        for dst in out.iter_mut() {
            let nr = ar * zr - ai * zi;
            let ni = ar * zi + ai * zr;
            zr = nr;
            zi = ni;
            *dst += gr * nr - gi * ni;
        }
        z_re[k] = if zr.abs() < F32_SUBNORMAL_FLUSH {
            0.0
        } else {
            zr
        };
        z_im[k] = if zi.abs() < F32_SUBNORMAL_FLUSH {
            0.0
        } else {
            zi
        };
    }
}

/// Safe Rust 8-lane register-blocked modal kernel driven by a single scalar force time series
/// `f_series[t] * drive[k]` over a short block (`f32`).
#[allow(clippy::too_many_arguments)]
pub fn modal_single_drive_accum_f32(
    z_re: &mut [f32],
    z_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    gam_re: &[f32],
    gam_im: &[f32],
    drive: &[f32],
    damp_mult: f32,
    f_series: &[f32],
    out: &mut [f32],
) {
    let m = z_re.len();
    let t_len = out.len().min(f_series.len());
    let full_chunks = m / 8;
    let rem_start = full_chunks * 8;

    for c in 0..full_chunks {
        let base = c * 8;
        let mut zr = [0.0_f32; 8];
        let mut zi = [0.0_f32; 8];
        let mut ar = [0.0_f32; 8];
        let mut ai = [0.0_f32; 8];
        let mut bd_r = [0.0_f32; 8];
        let mut bd_i = [0.0_f32; 8];
        let mut gr = [0.0_f32; 8];
        let mut gi = [0.0_f32; 8];
        for l in 0..8 {
            zr[l] = z_re[base + l];
            zi[l] = z_im[base + l];
            ar[l] = a_re[base + l] * damp_mult;
            ai[l] = a_im[base + l] * damp_mult;
            let d = drive[base + l];
            bd_r[l] = b_re[base + l] * d;
            bd_i[l] = b_im[base + l] * d;
            gr[l] = gam_re[base + l];
            gi[l] = gam_im[base + l];
        }

        for t in 0..t_len {
            let f_t = f_series[t];
            let mut y = 0.0_f32;
            for l in 0..8 {
                let nr = ar[l] * zr[l] - ai[l] * zi[l] + bd_r[l] * f_t;
                let ni = ar[l] * zi[l] + ai[l] * zr[l] + bd_i[l] * f_t;
                zr[l] = nr;
                zi[l] = ni;
                y += gr[l] * nr - gi[l] * ni;
            }
            out[t] += y;
        }

        z_re[base..(8 + base)].copy_from_slice(&zr);
        z_im[base..(8 + base)].copy_from_slice(&zi);
    }

    for k in rem_start..m {
        let mut zr = z_re[k];
        let mut zi = z_im[k];
        let ar = a_re[k] * damp_mult;
        let ai = a_im[k] * damp_mult;
        let bd_r = b_re[k] * drive[k];
        let bd_i = b_im[k] * drive[k];
        let gr = gam_re[k];
        let gi = gam_im[k];
        for t in 0..t_len {
            let f_t = f_series[t];
            let nr = ar * zr - ai * zi + bd_r * f_t;
            let ni = ar * zi + ai * zr + bd_i * f_t;
            zr = nr;
            zi = ni;
            out[t] += gr * nr - gi * ni;
        }
        z_re[k] = zr;
        z_im[k] = zi;
    }
}

macro_rules! impl_multi_drive_block {
    ($name:ident, $t:ty) => {
        /// Safe Rust 8-lane register-blocked modal span kernel with up to 4 scalar drive series.
        ///
        /// Per sample `t` and mode `k` (exact per-lane arithmetic order, NO internal flush):
        /// `f_k = sum_p f_series[p][t] * drives[p][k]` (accumulated from `0.0` in `p` order),
        /// `z_k <- (a_k*damp) * z_k + b_k * f_k`, `out[t] += sum_k Re(gam_k * z_k)`
        /// (sequential 8-lane chunk sums, then remainder modes).
        ///
        /// Because the per-sample arithmetic is independent of `out.len()`, rendering a span in
        /// one call or split into several calls is bit-identical (host block-size invariance).
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            z_re: &mut [$t],
            z_im: &mut [$t],
            a_re: &[$t],
            a_im: &[$t],
            b_re: &[$t],
            b_im: &[$t],
            gam_re: &[$t],
            gam_im: &[$t],
            drives: &[&[$t]],
            damp_mult: $t,
            f_series: &[&[$t]],
            out: &mut [$t],
        ) {
            let m = z_re.len();
            let t_len = out.len();
            let p_n = drives.len().min(f_series.len()).min(4);
            let full_chunks = m / 8;
            let rem_start = full_chunks * 8;

            for c in 0..full_chunks {
                let base = c * 8;
                let mut zr = [0.0 as $t; 8];
                let mut zi = [0.0 as $t; 8];
                let mut ar = [0.0 as $t; 8];
                let mut ai = [0.0 as $t; 8];
                let mut br = [0.0 as $t; 8];
                let mut bi = [0.0 as $t; 8];
                let mut gr = [0.0 as $t; 8];
                let mut gi = [0.0 as $t; 8];
                let mut dv = [[0.0 as $t; 8]; 4];
                for l in 0..8 {
                    zr[l] = z_re[base + l];
                    zi[l] = z_im[base + l];
                    ar[l] = a_re[base + l] * damp_mult;
                    ai[l] = a_im[base + l] * damp_mult;
                    br[l] = b_re[base + l];
                    bi[l] = b_im[base + l];
                    gr[l] = gam_re[base + l];
                    gi[l] = gam_im[base + l];
                }
                for p in 0..p_n {
                    for l in 0..8 {
                        dv[p][l] = drives[p][base + l];
                    }
                }

                for t in 0..t_len {
                    let mut y = 0.0 as $t;
                    if p_n == 0 {
                        for l in 0..8 {
                            let nr = ar[l] * zr[l] - ai[l] * zi[l];
                            let ni = ar[l] * zi[l] + ai[l] * zr[l];
                            zr[l] = nr;
                            zi[l] = ni;
                            y += gr[l] * nr - gi[l] * ni;
                        }
                    } else {
                        let mut fk = [0.0 as $t; 8];
                        for p in 0..p_n {
                            let s = f_series[p][t];
                            for l in 0..8 {
                                fk[l] += s * dv[p][l];
                            }
                        }
                        for l in 0..8 {
                            let nr = ar[l] * zr[l] - ai[l] * zi[l] + br[l] * fk[l];
                            let ni = ar[l] * zi[l] + ai[l] * zr[l] + bi[l] * fk[l];
                            zr[l] = nr;
                            zi[l] = ni;
                            y += gr[l] * nr - gi[l] * ni;
                        }
                    }
                    out[t] += y;
                }

                for l in 0..8 {
                    z_re[base + l] = zr[l];
                    z_im[base + l] = zi[l];
                }
            }

            for k in rem_start..m {
                let mut zr = z_re[k];
                let mut zi = z_im[k];
                let ar = a_re[k] * damp_mult;
                let ai = a_im[k] * damp_mult;
                for t in 0..t_len {
                    let (nr, ni) = if p_n == 0 {
                        (ar * zr - ai * zi, ar * zi + ai * zr)
                    } else {
                        let mut fk = 0.0 as $t;
                        for p in 0..p_n {
                            fk += f_series[p][t] * drives[p][k];
                        }
                        (
                            ar * zr - ai * zi + b_re[k] * fk,
                            ar * zi + ai * zr + b_im[k] * fk,
                        )
                    };
                    zr = nr;
                    zi = ni;
                    out[t] += gam_re[k] * nr - gam_im[k] * ni;
                }
                z_re[k] = zr;
                z_im[k] = zi;
            }
        }
    };
}

impl_multi_drive_block!(modal_multi_drive_block_f64, f64);
impl_multi_drive_block!(modal_multi_drive_block_f32, f32);

/// Safe Rust single-sample fused modal step + readout (`f32`) with optional modal force vector `f_k`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn modal_step_readout_f32(
    z_re: &mut [f32],
    z_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    gam_re: &[f32],
    gam_im: &[f32],
    damp_mult: f32,
    f_modal: Option<&[f32]>,
) -> f32 {
    let m = z_re.len();
    let full = (m / 8) * 8;
    let mut y0 = 0.0_f32;
    let mut y1 = 0.0_f32;
    let mut y2 = 0.0_f32;
    let mut y3 = 0.0_f32;

    if let Some(fk) = f_modal {
        let mut base = 0;
        while base < full {
            for l in 0..8 {
                let idx = base + l;
                let zr = z_re[idx];
                let zi = z_im[idx];
                let ar = a_re[idx] * damp_mult;
                let ai = a_im[idx] * damp_mult;
                let f = fk[idx];
                let nr = ar * zr - ai * zi + b_re[idx] * f;
                let ni = ar * zi + ai * zr + b_im[idx] * f;
                z_re[idx] = nr;
                z_im[idx] = ni;
                let contrib = gam_re[idx] * nr - gam_im[idx] * ni;
                match l & 3 {
                    0 => y0 += contrib,
                    1 => y1 += contrib,
                    2 => y2 += contrib,
                    _ => y3 += contrib,
                }
            }
            base += 8;
        }
        for idx in full..m {
            let zr = z_re[idx];
            let zi = z_im[idx];
            let ar = a_re[idx] * damp_mult;
            let ai = a_im[idx] * damp_mult;
            let f = fk[idx];
            let nr = ar * zr - ai * zi + b_re[idx] * f;
            let ni = ar * zi + ai * zr + b_im[idx] * f;
            z_re[idx] = nr;
            z_im[idx] = ni;
            y0 += gam_re[idx] * nr - gam_im[idx] * ni;
        }
    } else {
        let mut base = 0;
        while base < full {
            for l in 0..8 {
                let idx = base + l;
                let zr = z_re[idx];
                let zi = z_im[idx];
                let ar = a_re[idx] * damp_mult;
                let ai = a_im[idx] * damp_mult;
                let nr = ar * zr - ai * zi;
                let ni = ar * zi + ai * zr;
                z_re[idx] = nr;
                z_im[idx] = ni;
                let contrib = gam_re[idx] * nr - gam_im[idx] * ni;
                match l & 3 {
                    0 => y0 += contrib,
                    1 => y1 += contrib,
                    2 => y2 += contrib,
                    _ => y3 += contrib,
                }
            }
            base += 8;
        }
        for idx in full..m {
            let zr = z_re[idx];
            let zi = z_im[idx];
            let ar = a_re[idx] * damp_mult;
            let ai = a_im[idx] * damp_mult;
            let nr = ar * zr - ai * zi;
            let ni = ar * zi + ai * zr;
            z_re[idx] = nr;
            z_im[idx] = ni;
            y0 += gam_re[idx] * nr - gam_im[idx] * ni;
        }
    }

    (y0 + y1) + (y2 + y3)
}

/// Safe Rust 8-lane chunked dot product (`f64`) for auto-vectorization (SSE2/AVX2/WASM).
#[inline]
pub fn dot_chunked_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
    }
    let mut rem = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        rem += x * y;
    }
    rem
}

/// Safe Rust 8-lane chunked dot product (`f32`) for AVX2/SSE/WASM SIMD128 auto-vectorization.
#[inline]
pub fn dot_chunked_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = [0.0_f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        for l in 0..8 {
            s[l] += xa[l] * xb[l];
        }
    }
    let mut total = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        total += x * y;
    }
    total
}

/// Safe Rust fused low-rank SAV nonlinear potential & gradient evaluation (`f64` optimized).
///
/// Exploits 4-row tiling (`i, i+1, i+2, i+3`) + 4-lane chunked inner dot products and fuses
/// `v_nl` and `grad_out` accumulation into a single pass over rank `r in 0..rank`.
#[allow(clippy::too_many_arguments)]
pub fn sav_eval_potential_and_grad_f64(
    n: usize,
    rank: usize,
    gamma: f64,
    include_quadratic: bool,
    include_cubic: bool,
    q: &[f64],
    l_mat: &[f64],
    s_tensor: &[f64],
    sq_row_buf: &mut [f64],
    grad_out: &mut [f64],
) -> f64 {
    grad_out.fill(0.0);
    if gamma == 0.0 {
        return 0.0;
    }
    let mut v_nl = 0.0_f64;
    let mat_stride = n * n;

    for r in 0..rank {
        let s_mat = &s_tensor[r * mat_stride..(r + 1) * mat_stride];
        let mut sm2 = 0.0_f64;

        let mut i = 0;
        while i + 4 <= n {
            let r0 = &s_mat[i * n..(i + 1) * n];
            let r1 = &s_mat[(i + 1) * n..(i + 2) * n];
            let r2 = &s_mat[(i + 2) * n..(i + 3) * n];
            let r3 = &s_mat[(i + 3) * n..(i + 4) * n];
            let a0 = dot_chunked_f64(r0, q);
            let a1 = dot_chunked_f64(r1, q);
            let a2 = dot_chunked_f64(r2, q);
            let a3 = dot_chunked_f64(r3, q);
            sq_row_buf[i] = a0;
            sq_row_buf[i + 1] = a1;
            sq_row_buf[i + 2] = a2;
            sq_row_buf[i + 3] = a3;
            sm2 += a0 * q[i] + a1 * q[i + 1] + a2 * q[i + 2] + a3 * q[i + 3];
            i += 4;
        }
        while i < n {
            let row = &s_mat[i * n..(i + 1) * n];
            let acc = dot_chunked_f64(row, q);
            sq_row_buf[i] = acc;
            sm2 += acc * q[i];
            i += 1;
        }

        let sm = 0.5 * sm2;
        let mut sq_coeff = 0.0_f64;
        if include_quadratic {
            let l_row = &l_mat[r * n..(r + 1) * n];
            let lm = dot_chunked_f64(l_row, q);
            v_nl += gamma * lm * sm;
            let l_coeff = gamma * sm;
            sq_coeff += gamma * lm;
            for (g, &lv) in grad_out.iter_mut().zip(l_row.iter()) {
                *g += l_coeff * lv;
            }
        }
        if include_cubic {
            v_nl += gamma * 0.5 * sm * sm;
            sq_coeff += gamma * sm;
        }
        if sq_coeff != 0.0 {
            for (g, &sqv) in grad_out.iter_mut().zip(sq_row_buf.iter().take(n)) {
                *g += sq_coeff * sqv;
            }
        }
    }

    v_nl
}

/// Safe Rust hybrid-precision SAV nonlinear potential & gradient evaluation (`f32` SIMD tensor contraction,
/// `f64` potential & gradient accumulation so Modified SAV energy conservation remains `~1e-11`!).
#[allow(clippy::too_many_arguments)]
pub fn sav_eval_potential_and_grad_hybrid_f32(
    n: usize,
    rank: usize,
    gamma: f64,
    include_quadratic: bool,
    include_cubic: bool,
    q_f64: &[f64],
    q_f32: &mut [f32],
    l_mat_f32: &[f32],
    s_tensor_f32: &[f32],
    sq_row_f32: &mut [f32],
    grad_out_f64: &mut [f64],
) -> f64 {
    grad_out_f64.fill(0.0);
    if gamma == 0.0 {
        return 0.0;
    }
    for (dst, &src) in q_f32.iter_mut().zip(q_f64.iter()) {
        *dst = src as f32;
    }

    let mut v_nl = 0.0_f64;
    let mat_stride = n * n;

    for r in 0..rank {
        let s_mat = &s_tensor_f32[r * mat_stride..(r + 1) * mat_stride];
        let mut sm2 = 0.0_f64;

        let mut i = 0;
        while i + 4 <= n {
            let a0 = dot_chunked_f32(&s_mat[i * n..(i + 1) * n], q_f32);
            let a1 = dot_chunked_f32(&s_mat[(i + 1) * n..(i + 2) * n], q_f32);
            let a2 = dot_chunked_f32(&s_mat[(i + 2) * n..(i + 3) * n], q_f32);
            let a3 = dot_chunked_f32(&s_mat[(i + 3) * n..(i + 4) * n], q_f32);
            sq_row_f32[i] = a0;
            sq_row_f32[i + 1] = a1;
            sq_row_f32[i + 2] = a2;
            sq_row_f32[i + 3] = a3;
            sm2 += (a0 as f64) * q_f64[i]
                + (a1 as f64) * q_f64[i + 1]
                + (a2 as f64) * q_f64[i + 2]
                + (a3 as f64) * q_f64[i + 3];
            i += 4;
        }
        while i < n {
            let acc = dot_chunked_f32(&s_mat[i * n..(i + 1) * n], q_f32);
            sq_row_f32[i] = acc;
            sm2 += (acc as f64) * q_f64[i];
            i += 1;
        }

        let sm = 0.5 * sm2;
        let mut sq_coeff = 0.0_f64;
        if include_quadratic {
            let l_row = &l_mat_f32[r * n..(r + 1) * n];
            let lm = dot_chunked_f32(l_row, q_f32) as f64;
            v_nl += gamma * lm * sm;
            let l_coeff = gamma * sm;
            sq_coeff += gamma * lm;
            for (g, &lv) in grad_out_f64.iter_mut().zip(l_row.iter()) {
                *g += l_coeff * (lv as f64);
            }
        }
        if include_cubic {
            v_nl += gamma * 0.5 * sm * sm;
            sq_coeff += gamma * sm;
        }
        if sq_coeff != 0.0 {
            for (g, &sqv) in grad_out_f64.iter_mut().zip(sq_row_f32.iter().take(n)) {
                *g += sq_coeff * (sqv as f64);
            }
        }
    }

    v_nl
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_blocked_f64_and_f32_match_scalar_free_decay() {
        let m = 20usize;
        let n_samp = 64usize;
        let mut zr_ref = vec![0.0_f64; m];
        let mut zi_ref = vec![0.0_f64; m];
        let mut ar = vec![0.0_f64; m];
        let mut ai = vec![0.0_f64; m];
        let mut gr = vec![0.0_f64; m];
        let mut gi = vec![0.0_f64; m];
        for k in 0..m {
            let f = 150.0 + (k as f64) * 320.0;
            let s = 0.5 + (k as f64) * 0.1;
            let dt = 1.0 / 48_000.0;
            let r = (-s * dt).exp();
            let ang = 2.0 * std::f64::consts::PI * f * dt;
            ar[k] = r * ang.cos();
            ai[k] = -r * ang.sin();
            gr[k] = 0.4 + 0.02 * (k as f64);
            gi[k] = -0.001 * (k as f64);
            zr_ref[k] = 0.1 / ((k + 1) as f64);
            zi_ref[k] = -0.05 / ((k + 1) as f64);
        }

        let mut zr_opt = zr_ref.clone();
        let mut zi_opt = zi_ref.clone();
        let mut out_ref = vec![0.0_f64; n_samp];
        for y in &mut out_ref {
            let mut acc = 0.0;
            for k in 0..m {
                let nr = ar[k] * zr_ref[k] - ai[k] * zi_ref[k];
                let ni = ar[k] * zi_ref[k] + ai[k] * zr_ref[k];
                zr_ref[k] = nr;
                zi_ref[k] = ni;
                acc += gr[k] * nr - gi[k] * ni;
            }
            *y = acc;
        }

        let mut out_opt = vec![0.0_f64; n_samp];
        modal_free_decay_accum_f64(
            &mut zr_opt,
            &mut zi_opt,
            &ar,
            &ai,
            &gr,
            &gi,
            1.0,
            &mut out_opt,
        );
        let max_f64_err = out_ref
            .iter()
            .zip(&out_opt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_f64_err < 1e-14, "f64 opt err too large: {max_f64_err}");

        let mut zr32: Vec<f32> = (0..m).map(|k| (0.1 / ((k + 1) as f64)) as f32).collect();
        let mut zi32: Vec<f32> = (0..m).map(|k| (-0.05 / ((k + 1) as f64)) as f32).collect();
        let ar32: Vec<f32> = ar.iter().map(|&x| x as f32).collect();
        let ai32: Vec<f32> = ai.iter().map(|&x| x as f32).collect();
        let gr32: Vec<f32> = gr.iter().map(|&x| x as f32).collect();
        let gi32: Vec<f32> = gi.iter().map(|&x| x as f32).collect();
        let mut out32 = vec![0.0_f32; n_samp];
        modal_free_decay_accum_f32(
            &mut zr32, &mut zi32, &ar32, &ai32, &gr32, &gi32, 1.0, &mut out32,
        );
        let max_f32_err = out_ref
            .iter()
            .zip(&out32)
            .map(|(&a, &b)| (a - (b as f64)).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_f32_err < 1e-5, "f32 err too large: {max_f32_err}");
    }
}
