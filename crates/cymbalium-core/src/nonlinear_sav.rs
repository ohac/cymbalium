//! Full Nonlinear Modal SAV Integrator & Versioned `CMYN` v1 Coupling Format (CY6c).
//!
//! Faithfully ports `cymbal_lab.nonlinear_modal` in `f64` scalar precision:
//! - Versioned `cymbalium-nonlinear-v1` JSON manifest + little-endian `CMYN` v1 binary payload
//!   storing precomputed low-rank SVD von Kármán / Sanders–Koiter membrane strain tensors
//!   (`coupled_indices: [u32; N_nl]`, `L_mat: [f64; R * N_nl]`, `S_tensor: [f64; R * N_nl * N_nl]`)
//!   with SHA-256 verification, dimension/rank/byte safety caps, symmetry & finiteness checks.
//! - Zero runtime FEM, zero dense O(N_nl^4) tensors.
//! - Unconditionally stable Scalar Auxiliary Variable (SAV) trapezoidal scheme with exact
//!   closed-form Sherman–Morrison rank-1 solve (zero Newton iterations, zero artificial clipping).
//! - Supports BOTH CY4 exact damped 3-level prewarping (`exact_damped_prewarp = true`) and
//!   CY3 undamped prewarping (`false`).
//! - Tracks BOTH **Modified SAV Energy** (`E_mod = E_kin + U2_half + 0.5*psi^2 - C0`, discrete
//!   work/damping balance to ~1e-14) AND **Physical Mechanical Energy**
//!   (`E_phys = E_kin + U2_curr + V_nl(q_curr)`) AND **Auxiliary Variable Consistency**
//!   (`|0.5*psi^2 - (V_nl + C0)|`) explicitly distinguishing Modified vs Physical energy!

use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{CymbaliumError, Result};
use crate::filter::StreamingDecimator;
use crate::json::{parse_json, JsonValue};
use crate::kernels::{
    sav_eval_potential_and_grad_f64, sav_eval_potential_and_grad_hybrid_f32, ComputeBackend,
};
use crate::mode_bank::{ModeBank, ProvenanceInfo};
use crate::sha256::sha256_hex;

/// Expected nonlinear manifest schema identifier.
pub const NL_FORMAT_VERSION_STR: &str = "cymbalium-nonlinear-v1";
/// Binary file magic bytes for nonlinear coupling payloads.
pub const NL_BINARY_MAGIC: &[u8; 4] = b"CMYN";
/// Binary header version.
pub const NL_BINARY_VERSION: u32 = 1;
/// Hard safety bounds against malformed/oversized nonlinear coupling assets.
pub const MAX_NL_BINARY_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_NL_MODES: usize = 256;
pub const MAX_STRAIN_RANK: usize = 64;

/// JSON manifest metadata accompanying a `*.cmyn.bin` nonlinear coupling payload.
#[derive(Debug, Clone)]
pub struct NonlinearCouplingManifest {
    pub format_version: String,
    pub instrument_id: String,
    pub generator_version: String,
    pub source_artifact_hash: String,
    pub n_coupled: usize,
    pub strain_rank: usize,
    pub oversample: usize,
    pub relaxation_factor: f64,
    pub include_quadratic: bool,
    pub include_cubic: bool,
    pub physical_impulse_scale: f64,
    pub sav_shift_c0: f64,
    pub exact_damped_prewarp: bool,
    pub svd_strain_energy_captured: f64,
    pub binary_file: String,
    pub binary_endianness: String,
    pub binary_float_type: String,
    pub binary_byte_length: usize,
    pub binary_sha256: String,
    pub provenance: ProvenanceInfo,
}

/// Validated low-rank physical nonlinear membrane strain coupling bank.
#[derive(Debug, Clone)]
pub struct NonlinearCouplingBank {
    pub manifest: NonlinearCouplingManifest,
    /// Indices into the parent `ModeBank` (`len == n_coupled`, strictly ascending & unique).
    pub coupled_indices: Vec<usize>,
    /// Row-major `R x N_nl` linear curvature membrane strain matrix `L_mat`.
    pub l_mat: Vec<f64>,
    /// Row-major `R x N_nl x N_nl` symmetric quadratic von Kármán strain tensor `S_tensor`.
    pub s_tensor: Vec<f64>,
}

impl NonlinearCouplingBank {
    /// Load and strictly validate a `*.cmyn.json` manifest and paired `*.cmyn.bin`.
    pub fn load_manifest_file(manifest_path: &Path) -> Result<Self> {
        let text = fs::read_to_string(manifest_path)?;
        let root = parse_json(&text)?;
        let manifest = parse_nl_manifest(&root)?;
        let bin_path: PathBuf = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(&manifest.binary_file);
        let bytes = fs::read(&bin_path)?;
        Self::from_manifest_and_bytes(manifest, &bytes)
    }

    /// Parse and strictly validate binary payload bytes against its manifest.
    pub fn from_manifest_and_bytes(
        manifest: NonlinearCouplingManifest,
        bytes: &[u8],
    ) -> Result<Self> {
        Self::from_manifest_and_bytes_inner(manifest, bytes, true)
    }

    fn from_manifest_and_bytes_inner(
        manifest: NonlinearCouplingManifest,
        bytes: &[u8],
        verify_sha256: bool,
    ) -> Result<Self> {
        if manifest.format_version != NL_FORMAT_VERSION_STR {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported nonlinear format_version '{}', expected '{NL_FORMAT_VERSION_STR}'",
                manifest.format_version
            )));
        }
        if manifest.binary_endianness != "little" || manifest.binary_float_type != "f64" {
            return Err(CymbaliumError::InvalidModeData(
                "nonlinear binary must be little-endian f64".into(),
            ));
        }
        if bytes.len() > MAX_NL_BINARY_BYTES {
            return Err(CymbaliumError::InvalidModeData(format!(
                "nonlinear binary size {} exceeds safety cap {MAX_NL_BINARY_BYTES}",
                bytes.len()
            )));
        }
        if bytes.len() != manifest.binary_byte_length {
            return Err(CymbaliumError::InvalidModeData(format!(
                "nonlinear binary length mismatch: actual {} != manifest {}",
                bytes.len(),
                manifest.binary_byte_length
            )));
        }
        if verify_sha256 {
            let actual_sha = sha256_hex(bytes);
            if actual_sha != manifest.binary_sha256 {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "nonlinear binary SHA-256 mismatch: actual {actual_sha} != manifest {}",
                    manifest.binary_sha256
                )));
            }
        }

        let mut pos = 0usize;
        let read_bytes = |pos: &mut usize, n: usize| -> Result<&[u8]> {
            if bytes.len().saturating_sub(*pos) < n {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "unexpected EOF in CMYN binary at offset {}",
                    *pos
                )));
            }
            let s = &bytes[*pos..*pos + n];
            *pos += n;
            Ok(s)
        };
        let read_u32 = |pos: &mut usize| -> Result<u32> {
            let b = read_bytes(pos, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };

        let magic = read_bytes(&mut pos, 4)?;
        if magic != NL_BINARY_MAGIC {
            return Err(CymbaliumError::InvalidModeData(
                "invalid CMYN magic header".into(),
            ));
        }
        let version = read_u32(&mut pos)?;
        if version != NL_BINARY_VERSION {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported CMYN binary version {version}"
            )));
        }
        let flags = read_u32(&mut pos)?;
        if flags != 0 {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported non-zero CMYN flags {flags}"
            )));
        }
        let n_coupled = read_u32(&mut pos)? as usize;
        let strain_rank = read_u32(&mut pos)? as usize;
        let _reserved = read_u32(&mut pos)?;

        if n_coupled == 0 || n_coupled > MAX_NL_MODES {
            return Err(CymbaliumError::InvalidModeData(format!(
                "CMYN n_coupled {n_coupled} out of range 1..={MAX_NL_MODES}"
            )));
        }
        if strain_rank == 0 || strain_rank > MAX_STRAIN_RANK {
            return Err(CymbaliumError::InvalidModeData(format!(
                "CMYN strain_rank {strain_rank} out of range 1..={MAX_STRAIN_RANK}"
            )));
        }
        if n_coupled != manifest.n_coupled || strain_rank != manifest.strain_rank {
            return Err(CymbaliumError::InvalidModeData(
                "CMYN binary header dimensions do not match JSON manifest".into(),
            ));
        }

        let mut coupled_indices = Vec::with_capacity(n_coupled);
        let idx_bytes = read_bytes(&mut pos, n_coupled * 4)?;
        let (idx_chunks, _) = idx_bytes.as_chunks::<4>();
        for &c in idx_chunks {
            coupled_indices.push(u32::from_le_bytes(c) as usize);
        }

        let read_f64_vec = |pos: &mut usize, count: usize, name: &str| -> Result<Vec<f64>> {
            let raw = read_bytes(pos, count * 8)?;
            let (chunks, _) = raw.as_chunks::<8>();
            let mut out = Vec::with_capacity(count);
            for (i, &c) in chunks.iter().enumerate() {
                let v = f64::from_le_bytes(c);
                if !v.is_finite() {
                    return Err(CymbaliumError::InvalidModeData(format!(
                        "non-finite f64 in CMYN {name}[{i}]"
                    )));
                }
                out.push(v);
            }
            Ok(out)
        };

        let l_mat = read_f64_vec(&mut pos, strain_rank * n_coupled, "l_mat")?;
        let s_tensor = read_f64_vec(&mut pos, strain_rank * n_coupled * n_coupled, "s_tensor")?;

        if pos != bytes.len() {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unexpected {} trailing bytes in CMYN binary",
                bytes.len() - pos
            )));
        }

        let bank = Self {
            manifest,
            coupled_indices,
            l_mat,
            s_tensor,
        };
        bank.validate_basic()?;
        Ok(bank)
    }

    /// Parse CMYN v1 manifest JSON and binary payload purely from memory (zero filesystem I/O, WASM-ready!).
    pub fn from_manifest_json_and_bytes(manifest_json: &str, bytes: &[u8]) -> Result<Self> {
        let root = parse_json(manifest_json)?;
        let manifest = parse_nl_manifest(&root)?;
        Self::from_manifest_and_bytes(manifest, bytes)
    }

    /// Parse compile-time embedded CMYN v1 bytes already covered by an outer module SHA-256.
    pub fn from_manifest_json_and_bytes_embedded(
        manifest_json: &str,
        bytes: &[u8],
    ) -> Result<Self> {
        let root = parse_json(manifest_json)?;
        let manifest = parse_nl_manifest(&root)?;
        Self::from_manifest_and_bytes_inner(manifest, bytes, false)
    }

    /// Approximate in-memory footprint of the nonlinear coupling tensors [bytes].
    pub fn memory_bytes(&self) -> usize {
        self.coupled_indices.len() * 8 + self.l_mat.len() * 8 + self.s_tensor.len() * 8
    }

    pub fn validate_basic(&self) -> Result<()> {
        let m = &self.manifest;
        if !(1..=8).contains(&m.oversample) {
            return Err(CymbaliumError::InvalidModeData(format!(
                "CMYN oversample {} out of range 1..=8",
                m.oversample
            )));
        }
        if !m.relaxation_factor.is_finite() || !(0.0..=2.0).contains(&m.relaxation_factor) {
            return Err(CymbaliumError::InvalidModeData(format!(
                "CMYN relaxation_factor {} out of range [0, 2]",
                m.relaxation_factor
            )));
        }
        if !m.sav_shift_c0.is_finite() || m.sav_shift_c0 <= 0.0 {
            return Err(CymbaliumError::InvalidModeData(
                "CMYN sav_shift_c0 must be finite and > 0".into(),
            ));
        }
        if !m.physical_impulse_scale.is_finite() || m.physical_impulse_scale <= 0.0 {
            return Err(CymbaliumError::InvalidModeData(
                "CMYN physical_impulse_scale must be finite and > 0".into(),
            ));
        }
        for w in self.coupled_indices.windows(2) {
            if w[0] >= w[1] {
                return Err(CymbaliumError::InvalidModeData(
                    "CMYN coupled_indices must be strictly increasing and unique".into(),
                ));
            }
        }
        Ok(())
    }

    /// Validate that all coupled indices exist inside `parent_bank`.
    pub fn validate_against_mode_bank(&self, parent_bank: &ModeBank) -> Result<()> {
        self.validate_basic()?;
        let m_tot = parent_bank.mode_count();
        for &idx in &self.coupled_indices {
            if idx >= m_tot {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "CMYN coupled index {idx} >= parent mode_count {m_tot}"
                )));
            }
        }
        Ok(())
    }
}

fn parse_nl_manifest(root: &JsonValue) -> Result<NonlinearCouplingManifest> {
    let prov = root.req_obj("provenance")?;
    Ok(NonlinearCouplingManifest {
        format_version: root.req_str("format_version")?,
        instrument_id: root.req_str("instrument_id")?,
        generator_version: root.req_str("generator_version")?,
        source_artifact_hash: root.req_str("source_artifact_hash")?,
        n_coupled: root.req_u64("n_coupled")? as usize,
        strain_rank: root.req_u64("strain_rank")? as usize,
        oversample: root.req_u64("oversample")? as usize,
        relaxation_factor: root.req_f64("relaxation_factor")?,
        include_quadratic: root.opt_bool("include_quadratic")?.unwrap_or(true),
        include_cubic: root.opt_bool("include_cubic")?.unwrap_or(true),
        physical_impulse_scale: root.req_f64("physical_impulse_scale")?,
        sav_shift_c0: root.req_f64("sav_shift_c0")?,
        exact_damped_prewarp: root.opt_bool("exact_damped_prewarp")?.unwrap_or(true),
        svd_strain_energy_captured: root.opt_f64("svd_strain_energy_captured")?.unwrap_or(0.0),
        binary_file: root.req_str("binary_file")?,
        binary_endianness: root.req_str("binary_endianness")?,
        binary_float_type: root.req_str("binary_float_type")?,
        binary_byte_length: root.req_u64("binary_byte_length")? as usize,
        binary_sha256: root.req_str("binary_sha256")?,
        provenance: ProvenanceInfo {
            origin_phase: prov.req_str("origin_phase")?,
            physical_model: prov.req_str("physical_model")?,
            calibration_basis: prov.req_str("calibration_basis")?,
            license_status: prov.req_str("license_status")?,
            redistribution_note: prov.req_str("redistribution_note")?,
        },
    })
}

/// Comprehensive energy & numerical audit diagnostics emitted by `SavNonlinearState`.
///
/// Explicitly separates **Modified SAV Energy** (`E_mod`) from **Physical Mechanical Energy**
/// (`E_phys`) and tracks auxiliary variable drift `|0.5*psi^2 - (V_nl + C0)|`.
#[derive(Debug, Clone, Default)]
pub struct SavDiagnostics {
    pub n_coupled: usize,
    pub strain_rank: usize,
    pub oversample: usize,
    pub relaxation_factor: f64,
    pub exact_damped_prewarp: bool,
    pub max_modified_energy_balance_err: f64,
    pub rel_modified_energy_balance_err: f64,
    pub max_aux_consistency_err_j: f64,
    pub final_modified_energy_j: f64,
    pub final_physical_energy_j: f64,
    pub cum_work_j: f64,
    pub cum_damping_j: f64,
    pub peak_energy_j: f64,
    pub peak_v_nl_ratio: f64,
    pub sav_min_arg: f64,
    pub steps_executed: u64,
    pub sav_guard_triggered: bool,
}

/// Stateful streaming SAV nonlinear modal integrator (`f64` scalar, Sherman–Morrison rank-1).
///
/// Steps at `oversample * sample_rate` and downsamples cleanly via `StreamingDecimator`.
/// Strictly block-size invariant!
#[derive(Debug, Clone)]
pub struct SavNonlinearState {
    coupling: NonlinearCouplingBank,
    backend: ComputeBackend,
    sample_rate: u32,
    oversample: usize,
    dt: f64,
    n_nl: usize,
    rank: usize,
    gamma_nl: f64,
    include_quadratic: bool,
    include_cubic: bool,
    c0: f64,
    disable_damping: bool,

    // Prewarped modal coefficients (always f64 for exact pole & SAV energy accuracy)
    omega2: Vec<f64>,
    sigma: Vec<f64>,
    inv_a: Vec<f64>,
    out_weights: Vec<f64>,

    // Mutable continuous SAV states
    q_prev: Vec<f64>,
    q_curr: Vec<f64>,
    psi_half: f64,
    e_init: f64,

    // Optional f32 tensor caches for hybrid-precision SIMD contraction (F32 backend)
    l_mat_f32: Vec<f32>,
    s_tensor_f32: Vec<f32>,
    q_f32_buf: Vec<f32>,
    sq_row_f32_buf: Vec<f32>,

    // Scratch buffers (zero per-step heap allocations!)
    sq_buf: Vec<f64>, // R * N_nl (used by F64Reference; first N_nl used by F64Optimized)
    s_m_buf: Vec<f64>, // R
    l_m_buf: Vec<f64>, // R
    grad_buf: Vec<f64>, // N_nl
    g_n_buf: Vec<f64>, // N_nl
    d_vec_buf: Vec<f64>,

    decimator: StreamingDecimator,
    diag: SavDiagnostics,
}

impl SavNonlinearState {
    /// Construct a stateful SAV integrator using `ComputeBackend::F64Reference`.
    pub fn new(
        bank: &ModeBank,
        coupling: NonlinearCouplingBank,
        sample_rate: u32,
        disable_damping: bool,
    ) -> Result<Self> {
        Self::new_with_backend(
            bank,
            coupling,
            sample_rate,
            disable_damping,
            ComputeBackend::F64Reference,
        )
    }

    /// Construct a stateful SAV integrator for `coupling` coupled to `bank` with an explicit backend.
    pub fn new_with_backend(
        bank: &ModeBank,
        coupling: NonlinearCouplingBank,
        sample_rate: u32,
        disable_damping: bool,
        backend: ComputeBackend,
    ) -> Result<Self> {
        coupling.validate_against_mode_bank(bank)?;
        let ov = coupling.manifest.oversample;
        let fs_int = (sample_rate as f64) * (ov as f64);
        let dt = 1.0 / fs_int;
        let n_nl = coupling.coupled_indices.len();
        let rank = coupling.manifest.strain_rank;
        let gamma_nl = coupling.manifest.relaxation_factor;
        let c0 = coupling.manifest.sav_shift_c0;
        let exact_damped = coupling.manifest.exact_damped_prewarp;

        let sqrt_m = bank.manifest.geometry_material.shell_mass_kg.sqrt();
        let j_scale = coupling.manifest.physical_impulse_scale;

        let mut omega2 = Vec::with_capacity(n_nl);
        let mut sigma = Vec::with_capacity(n_nl);
        let mut inv_a = Vec::with_capacity(n_nl);
        let mut out_weights = Vec::with_capacity(n_nl);
        let inv_dt2 = 1.0 / (dt * dt);

        for &idx in &coupling.coupled_indices {
            let w = 2.0 * PI * bank.frequencies_hz[idx];
            let s_raw = bank.decay_rates[idx];
            let (w2_eff, s_eff) = if exact_damped {
                let wd = (w * w - s_raw * s_raw).max(1e-12).sqrt();
                let theta = wd * dt;
                if theta < 1.35 {
                    let r_pole = (-s_raw * dt).exp();
                    let cos_th = theta.cos().max(1e-30);
                    let w2 = ((1.0 / r_pole + r_pole) / cos_th - 2.0) * inv_dt2;
                    let s_p = (s_raw * dt).sinh() / (dt * cos_th);
                    (w2, s_p)
                } else {
                    (w * w, s_raw)
                }
            } else {
                let wdt = w * dt;
                let w2 = if wdt < 1.35 {
                    2.0 * (1.0 - wdt.cos()) / ((dt * dt) * wdt.cos().max(1e-30))
                } else {
                    w * w
                };
                (w2, s_raw)
            };

            let s_use = if disable_damping { 0.0 } else { s_eff };
            let a_d = 2.0 * inv_dt2 + 2.0 * s_use / dt + w2_eff;
            let si_to_audio = (bank.excitation_gains[idx] * sqrt_m) / j_scale;

            omega2.push(w2_eff);
            sigma.push(s_use);
            inv_a.push(1.0 / a_d);
            out_weights.push(bank.radiation_weights[idx] * si_to_audio);
        }

        let psi_half = (2.0 * c0).sqrt();
        let e_init = 0.5 * psi_half * psi_half;

        let diag = SavDiagnostics {
            n_coupled: n_nl,
            strain_rank: rank,
            oversample: ov,
            relaxation_factor: gamma_nl,
            exact_damped_prewarp: exact_damped,
            sav_min_arg: c0,
            ..SavDiagnostics::default()
        };

        let (l_mat_f32, s_tensor_f32, q_f32_buf, sq_row_f32_buf) = if backend == ComputeBackend::F32
        {
            (
                coupling.l_mat.iter().map(|&v| v as f32).collect(),
                coupling.s_tensor.iter().map(|&v| v as f32).collect(),
                vec![0.0_f32; n_nl],
                vec![0.0_f32; n_nl],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            include_quadratic: coupling.manifest.include_quadratic,
            include_cubic: coupling.manifest.include_cubic,
            coupling,
            backend,
            sample_rate,
            oversample: ov,
            dt,
            n_nl,
            rank,
            gamma_nl,
            c0,
            disable_damping,
            omega2,
            sigma,
            inv_a,
            out_weights,
            q_prev: vec![0.0; n_nl],
            q_curr: vec![0.0; n_nl],
            psi_half,
            e_init,
            l_mat_f32,
            s_tensor_f32,
            q_f32_buf,
            sq_row_f32_buf,
            sq_buf: vec![0.0; rank * n_nl],
            s_m_buf: vec![0.0; rank],
            l_m_buf: vec![0.0; rank],
            grad_buf: vec![0.0; n_nl],
            g_n_buf: vec![0.0; n_nl],
            d_vec_buf: vec![0.0; n_nl],
            decimator: StreamingDecimator::new(ov)?,
            diag,
        })
    }

    /// Runtime memory footprint of SAV state and scratch buffers (excluding coupling bank) [bytes].
    pub fn dsp_state_bytes(&self) -> usize {
        (self.omega2.len()
            + self.sigma.len()
            + self.inv_a.len()
            + self.out_weights.len()
            + self.q_prev.len()
            + self.q_curr.len()
            + self.sq_buf.len()
            + self.s_m_buf.len()
            + self.l_m_buf.len()
            + self.grad_buf.len()
            + self.g_n_buf.len()
            + self.d_vec_buf.len())
            * 8
            + (self.l_mat_f32.len()
                + self.s_tensor_f32.len()
                + self.q_f32_buf.len()
                + self.sq_row_f32_buf.len())
                * 4
    }

    pub fn backend(&self) -> ComputeBackend {
        self.backend
    }

    pub fn oversample(&self) -> usize {
        self.oversample
    }

    pub fn n_coupled(&self) -> usize {
        self.n_nl
    }

    pub fn coupled_indices(&self) -> &[usize] {
        &self.coupling.coupled_indices
    }

    pub fn physical_impulse_scale(&self) -> f64 {
        self.coupling.manifest.physical_impulse_scale
    }

    pub fn diagnostics(&self) -> &SavDiagnostics {
        &self.diag
    }

    /// Override `relaxation_factor` (e.g. `0.0` to verify exact linear limit!).
    pub fn set_relaxation_factor(&mut self, gamma_nl: f64) {
        self.gamma_nl = gamma_nl;
        self.diag.relaxation_factor = gamma_nl;
    }

    /// Reset to exact rest (`q = 0`, `psi = sqrt(2*C0)`).
    pub fn reset(&mut self) {
        self.q_prev.fill(0.0);
        self.q_curr.fill(0.0);
        self.psi_half = (2.0 * self.c0).sqrt();
        self.e_init = 0.5 * self.psi_half * self.psi_half;
        self.decimator.reset();
        self.diag = SavDiagnostics {
            n_coupled: self.n_nl,
            strain_rank: self.rank,
            oversample: self.oversample,
            relaxation_factor: self.gamma_nl,
            exact_damped_prewarp: self.coupling.manifest.exact_damped_prewarp,
            sav_min_arg: self.c0,
            ..SavDiagnostics::default()
        };
    }

    /// Initialize with non-zero `(q_0, v_0)` using consistent 2nd-order backward step (for energy conservation tests).
    pub fn initialize_state(&mut self, q_init: &[f64], v_init: &[f64]) -> Result<()> {
        if q_init.len() != self.n_nl || v_init.len() != self.n_nl {
            return Err(CymbaliumError::InvalidParameter(
                "SAV initial state length mismatch".into(),
            ));
        }
        self.reset();
        self.q_curr.copy_from_slice(q_init);
        let v_nl_0 = self.eval_potential_and_grad();
        let dt = self.dt;
        for (k, &v0) in v_init.iter().enumerate().take(self.n_nl) {
            let a0 = -2.0 * self.sigma[k] * v0 - self.omega2[k] * self.q_curr[k] - self.grad_buf[k];
            self.q_prev[k] = self.q_curr[k] - dt * v0 + 0.5 * dt * dt * a0;
        }
        let sav_arg0 = v_nl_0 + self.c0;
        if sav_arg0 <= 0.0 {
            return Err(CymbaliumError::InvalidParameter(format!(
                "SAV shift C0={} insufficient for initial state: V_nl+C0={sav_arg0}",
                self.c0
            )));
        }
        self.psi_half = (2.0 * sav_arg0).sqrt();
        self.diag.sav_min_arg = sav_arg0;

        let mut e_kin = 0.0_f64;
        let mut u2_half = 0.0_f64;
        for k in 0..self.n_nl {
            let vh = (self.q_curr[k] - self.q_prev[k]) / dt;
            e_kin += 0.5 * vh * vh;
            u2_half += 0.25
                * self.omega2[k]
                * (self.q_curr[k] * self.q_curr[k] + self.q_prev[k] * self.q_prev[k]);
        }
        self.e_init = e_kin + u2_half + 0.5 * self.psi_half * self.psi_half;
        self.diag.peak_energy_j = (self.e_init - self.c0).max(1e-12);
        Ok(())
    }

    /// Evaluate exact low-rank potential `V_nl(q_curr)` and populate `self.grad_buf = dV_nl/dq`.
    fn eval_potential_and_grad(&mut self) -> f64 {
        let gamma = self.gamma_nl;
        if gamma == 0.0 {
            self.grad_buf.fill(0.0);
            return 0.0;
        }
        match self.backend {
            ComputeBackend::F64Optimized => {
                return sav_eval_potential_and_grad_f64(
                    self.n_nl,
                    self.rank,
                    gamma,
                    self.include_quadratic,
                    self.include_cubic,
                    &self.q_curr,
                    &self.coupling.l_mat,
                    &self.coupling.s_tensor,
                    &mut self.sq_buf[..self.n_nl],
                    &mut self.grad_buf,
                );
            }
            ComputeBackend::F32 => {
                return sav_eval_potential_and_grad_hybrid_f32(
                    self.n_nl,
                    self.rank,
                    gamma,
                    self.include_quadratic,
                    self.include_cubic,
                    &self.q_curr,
                    &mut self.q_f32_buf,
                    &self.l_mat_f32,
                    &self.s_tensor_f32,
                    &mut self.sq_row_f32_buf,
                    &mut self.grad_buf,
                );
            }
            ComputeBackend::F64Reference => {}
        }

        self.grad_buf.fill(0.0);
        let n = self.n_nl;
        let r_cnt = self.rank;
        let q = &self.q_curr;
        let s_t = &self.coupling.s_tensor;
        let l_m_mat = &self.coupling.l_mat;

        // Sq[r, i] = sum_j S[r, i, j] * q[j]; s_m[r] = 0.5 * dot(Sq[r], q)
        for r in 0..r_cnt {
            let r_s_off = r * n * n;
            let r_sq_off = r * n;
            let mut sm = 0.0_f64;
            for i in 0..n {
                let row_off = r_s_off + i * n;
                let mut acc = 0.0_f64;
                for (j, &qj) in q.iter().enumerate() {
                    acc += s_t[row_off + j] * qj;
                }
                self.sq_buf[r_sq_off + i] = acc;
                sm += acc * q[i];
            }
            self.s_m_buf[r] = 0.5 * sm;
        }

        let mut v_nl = 0.0_f64;
        if self.include_quadratic {
            for r in 0..r_cnt {
                let r_l_off = r * n;
                let mut lm = 0.0_f64;
                for (j, &qj) in q.iter().enumerate() {
                    lm += l_m_mat[r_l_off + j] * qj;
                }
                self.l_m_buf[r] = lm;
                let sm = self.s_m_buf[r];
                v_nl += gamma * lm * sm;
                let r_sq_off = r * n;
                for i in 0..n {
                    self.grad_buf[i] +=
                        gamma * (sm * l_m_mat[r_l_off + i] + lm * self.sq_buf[r_sq_off + i]);
                }
            }
        }

        if self.include_cubic {
            for r in 0..r_cnt {
                let sm = self.s_m_buf[r];
                v_nl += gamma * 0.5 * sm * sm;
                let r_sq_off = r * n;
                for i in 0..n {
                    self.grad_buf[i] += gamma * sm * self.sq_buf[r_sq_off + i];
                }
            }
        }

        v_nl
    }

    /// Execute one oversampled internal SAV step driven by SI modal force `f_n` (`len == n_nl`).
    ///
    /// Returns the unscaled oversampled audio readout (`dot(out_weights, v_center)`).
    pub fn step_internal(&mut self, f_n: &[f64]) -> f64 {
        let n = self.n_nl;
        let dt = self.dt;
        let inv_dt2 = 1.0 / (dt * dt);
        let use_nl = self.gamma_nl != 0.0;

        let (v_nl, has_g) = if use_nl {
            let v = self.eval_potential_and_grad();
            let sav_arg = v + self.c0;
            if sav_arg <= 1e-12 {
                self.diag.sav_guard_triggered = true;
                (v, false)
            } else {
                if sav_arg < self.diag.sav_min_arg {
                    self.diag.sav_min_arg = sav_arg;
                }
                let inv_sqrt = 1.0 / (2.0 * sav_arg).sqrt();
                for k in 0..n {
                    self.g_n_buf[k] = self.grad_buf[k] * inv_sqrt;
                }
                (v, true)
            }
        } else {
            (0.0, false)
        };

        // Closed-form Sherman–Morrison solve for d = (q^{n+1} - q^{n-1}) / 2
        let psi_next = if has_g {
            let mut g_dot_u = 0.0_f64;
            let mut g_dot_w = 0.0_f64;
            for (k, &fk) in f_n.iter().enumerate().take(n) {
                let rhs = fk
                    - self.omega2[k] * self.q_prev[k]
                    - (2.0 * inv_dt2) * (self.q_prev[k] - self.q_curr[k])
                    - self.psi_half * self.g_n_buf[k];
                let u_k = rhs * self.inv_a[k];
                let w_k = self.g_n_buf[k] * self.inv_a[k];
                self.d_vec_buf[k] = u_k; // store u temporarily
                g_dot_u += self.g_n_buf[k] * u_k;
                g_dot_w += self.g_n_buf[k] * w_k;
            }
            let coeff = 0.5 * g_dot_u / (1.0 + 0.5 * g_dot_w);
            let mut g_dot_d = 0.0_f64;
            for k in 0..n {
                let w_k = self.g_n_buf[k] * self.inv_a[k];
                let d_k = self.d_vec_buf[k] - coeff * w_k;
                self.d_vec_buf[k] = d_k;
                g_dot_d += self.g_n_buf[k] * d_k;
            }
            self.psi_half + g_dot_d
        } else {
            for (k, &fk) in f_n.iter().enumerate().take(n) {
                let rhs = fk
                    - self.omega2[k] * self.q_prev[k]
                    - (2.0 * inv_dt2) * (self.q_prev[k] - self.q_curr[k]);
                self.d_vec_buf[k] = rhs * self.inv_a[k];
            }
            self.psi_half
        };

        // Readout, exact discrete work & damping, and state advance
        let inv_dt = 1.0 / dt;
        let mut out_sample = 0.0_f64;
        let mut step_work = 0.0_f64;
        let mut step_damp = 0.0_f64;

        for (k, &fk) in f_n.iter().enumerate().take(n) {
            let d_k = self.d_vec_buf[k];
            let q_next = self.q_prev[k] + 2.0 * d_k;
            out_sample += self.out_weights[k] * (d_k * inv_dt);
            step_work += fk * d_k;
            if !self.disable_damping {
                step_damp += (2.0 * inv_dt) * self.sigma[k] * d_k * d_k;
            }
            self.q_prev[k] = self.q_curr[k];
            self.q_curr[k] = q_next;
        }
        self.psi_half = psi_next;
        self.diag.cum_work_j += step_work;
        self.diag.cum_damping_j += step_damp;

        // Track Modified SAV Energy vs Physical Mechanical Energy every 16 steps (and step 0)
        if self.diag.steps_executed.is_multiple_of(16) {
            let mut e_kin = 0.0_f64;
            let mut u2_half = 0.0_f64;
            let mut u2_curr = 0.0_f64;
            for k in 0..n {
                let v_fwd = (self.q_curr[k] - self.q_prev[k]) * inv_dt;
                e_kin += 0.5 * v_fwd * v_fwd;
                u2_half += 0.25
                    * self.omega2[k]
                    * (self.q_curr[k] * self.q_curr[k] + self.q_prev[k] * self.q_prev[k]);
                u2_curr += 0.5 * self.omega2[k] * self.q_curr[k] * self.q_curr[k];
            }
            let e_mod_tot = e_kin + u2_half + 0.5 * psi_next * psi_next;
            let bal_err = ((e_mod_tot - self.e_init)
                - (self.diag.cum_work_j - self.diag.cum_damping_j))
                .abs();
            if bal_err > self.diag.max_modified_energy_balance_err {
                self.diag.max_modified_energy_balance_err = bal_err;
            }
            let e_mod_shifted = e_mod_tot - self.c0;
            if e_mod_shifted > self.diag.peak_energy_j {
                self.diag.peak_energy_j = e_mod_shifted;
            }
            self.diag.final_modified_energy_j = e_mod_shifted;
            self.diag.final_physical_energy_j = e_kin + u2_curr + v_nl;

            let aux_err = (0.5 * psi_next * psi_next - (v_nl + self.c0)).abs();
            if aux_err > self.diag.max_aux_consistency_err_j {
                self.diag.max_aux_consistency_err_j = aux_err;
            }

            if u2_curr + v_nl.abs() > 1e-14 {
                let ratio = v_nl.abs() / (u2_curr + v_nl.abs());
                if ratio > self.diag.peak_v_nl_ratio {
                    self.diag.peak_v_nl_ratio = ratio;
                }
            }
            self.diag.rel_modified_energy_balance_err =
                self.diag.max_modified_energy_balance_err / self.diag.peak_energy_j.max(1e-12);
        }

        self.diag.steps_executed += 1;
        out_sample
    }

    /// Push `oversample` internal SAV outputs through the streaming Kaiser FIR decimator
    /// and return 1 audio-rate sample (strictly block-size invariant!).
    #[inline]
    pub fn decimate_output(&mut self, ov_samples: &[f64]) -> f64 {
        self.decimator.decimate_step(ov_samples)
    }

    #[allow(dead_code)]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}
