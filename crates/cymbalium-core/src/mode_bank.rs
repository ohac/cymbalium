//! Versioned Cymbalium mode bank format (`cymbalium-modebank-v1`, binary header `CMYM` v1).
//!
//! Layout:
//! - Human-readable JSON manifest (`*.cmym.json`) with instrument identity, provenance,
//!   geometry/material metadata, normalization contract, and SHA-256 of the binary payload.
//! - Tightly packed little-endian binary payload (`*.cmym.bin`):
//!   - 24-byte header: magic `b"CMYM"`, version `u32(1)`, flags `u32(0)`,
//!     `mode_count: u32`, `radial_grid_len: u32`, `mixing_block_count: u32`
//!   - Per-mode `f64` arrays: `frequencies_hz`, `decay_rates`, `excitation_gains`,
//!     `initial_phases`, `radiation_weights`
//!   - Spatial metadata: `nodal_diameters: [u32; M]`, `nodal_circles: [u32; M]`,
//!     `angular_parity: [i8; M]`, `radial_grid: [f64; G]`, `radial_profiles: [f64; M*G]`
//!   - Optional virtual-hammering mixing blocks (`B` blocks):
//!     each `block_len: u32`, `indices: [u32; L]`, `c_matrix: [f64; L*L]` (row-major).

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{CymbaliumError, Result};
use crate::json::{parse_json, JsonValue};
use crate::sha256::sha256_hex;

/// Expected manifest schema identifier.
pub const FORMAT_VERSION_STR: &str = "cymbalium-modebank-v1";
/// Binary file magic bytes.
pub const BINARY_MAGIC: &[u8; 4] = b"CMYM";
/// Binary header version.
pub const BINARY_VERSION: u32 = 1;
/// Hard safety bounds against malformed/corrupted files.
pub const MAX_BINARY_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_MODE_COUNT: usize = 8192;
pub const MAX_RADIAL_GRID_LEN: usize = 1024;
pub const MAX_MIXING_BLOCKS: usize = 256;

/// Natural log of 1000 (`T60 = LN_1000 / sigma`).
pub const LN_1000: f64 = 6.907_755_278_982_137;

/// Provenance and redistribution metadata for pre-publication license hygiene.
#[derive(Debug, Clone)]
pub struct ProvenanceInfo {
    pub origin_phase: String,
    pub physical_model: String,
    pub calibration_basis: String,
    pub license_status: String,
    pub redistribution_note: String,
}

/// Physical geometry and material summary metadata.
#[derive(Debug, Clone)]
pub struct GeometryMaterialMeta {
    pub profile_type: String,
    pub diameter_m: f64,
    pub thickness_summary: String,
    pub density_kg_m3: f64,
    pub youngs_modulus_pa: f64,
    pub poissons_ratio: f64,
    pub shell_mass_kg: f64,
}

/// Explicit normalization and default unidirectional strike contract.
#[derive(Debug, Clone)]
pub struct NormalizationContract {
    pub modal_mass: String,
    pub output_gain: f64,
    pub reference_impulse_scale: f64,
    pub default_contact_time_ms: f64,
    pub bell_radius_norm: f64,
    pub bow_radius_norm: f64,
    pub edge_radius_norm: f64,
    pub stick_hardness_scale: f64,
    pub bell_hardness_scale: f64,
    pub bell_level_trim_db: f64,
}

/// JSON manifest metadata accompanying a `.cmym.bin` payload.
#[derive(Debug, Clone)]
pub struct ModeBankManifest {
    pub format_version: String,
    pub instrument_id: String,
    pub display_name: String,
    pub family: String,
    pub description: String,
    pub generator_version: String,
    pub source_artifact_hash: String,
    pub sample_rate_origin_hz: u32,
    pub mode_count: usize,
    pub radial_grid_len: usize,
    pub mixing_block_count: usize,
    pub binary_file: String,
    pub binary_endianness: String,
    pub binary_float_type: String,
    pub binary_byte_length: usize,
    pub binary_sha256: String,
    pub provenance: ProvenanceInfo,
    pub geometry_material: GeometryMaterialMeta,
    pub normalization: NormalizationContract,
}

/// A single hybridized virtual-hammering modal mixing block (`out[idx] = C^T * base[idx]`).
#[derive(Debug, Clone)]
pub struct MixingBlock {
    pub indices: Vec<usize>,
    /// Row-major `L x L` matrix `C_blk`.
    pub c_matrix: Vec<f64>,
}

/// Validated, precomputed cymbal modal bank ready for `LinearModalEngine`.
#[derive(Debug, Clone)]
pub struct ModeBank {
    pub manifest: ModeBankManifest,
    pub frequencies_hz: Vec<f64>,
    pub decay_rates: Vec<f64>,
    pub excitation_gains: Vec<f64>,
    pub initial_phases: Vec<f64>,
    pub radiation_weights: Vec<f64>,
    pub nodal_diameters: Vec<u32>,
    pub nodal_circles: Vec<u32>,
    pub angular_parity: Vec<i8>,
    pub radial_grid: Vec<f64>,
    /// Row-major `M x G` radial mode shapes `W_k(r)`.
    pub radial_profiles: Vec<f64>,
    pub mixing_blocks: Vec<MixingBlock>,
}

/// Summary report produced by `ModeBank::validate_summary`.
#[derive(Debug, Clone)]
pub struct ValidationSummary {
    pub instrument_id: String,
    pub mode_count: usize,
    pub min_freq_hz: f64,
    pub max_freq_hz: f64,
    pub min_t60_s: f64,
    pub max_t60_s: f64,
    pub radial_grid_len: usize,
    pub mixing_block_count: usize,
    pub binary_bytes: usize,
    pub binary_sha256_verified: bool,
}

impl ModeBank {
    /// Load either a `*.cmym.json` manifest directly or a preset JSON pointing to a `mode_manifest`.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let root = parse_json(&text)?;

        // Allow passing a Preset JSON file that references `mode_manifest` relative to itself
        if let Some(rel_manifest) = root.get("mode_manifest").and_then(JsonValue::as_str) {
            let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
            let manifest_path = base_dir.join(rel_manifest);
            let mut bank = Self::load_manifest_file(&manifest_path)?;
            // Optional preset-level output_gain / contact_time overrides
            if let Some(g) = root.get("output_gain").and_then(JsonValue::as_f64) {
                if g > 0.0 {
                    bank.manifest.normalization.output_gain = g;
                }
            }
            if let Some(tc) = root
                .get("default_contact_time_ms")
                .and_then(JsonValue::as_f64)
            {
                if tc > 0.0 {
                    bank.manifest.normalization.default_contact_time_ms = tc;
                }
            }
            return Ok(bank);
        }

        Self::load_manifest_file(path)
    }

    /// Load and strictly validate a `*.cmym.json` manifest and its paired `*.cmym.bin`.
    pub fn load_manifest_file(manifest_path: &Path) -> Result<Self> {
        let text = fs::read_to_string(manifest_path)?;
        let root = parse_json(&text)?;
        let manifest = parse_manifest(&root)?;

        let bin_path: PathBuf = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(&manifest.binary_file);
        let bytes = fs::read(&bin_path)?;
        Self::from_manifest_and_bytes(manifest, &bytes)
    }

    /// Parse manifest JSON and binary payload purely from memory (zero filesystem I/O, WASM-ready!).
    pub fn from_manifest_json_and_bytes(manifest_json: &str, bytes: &[u8]) -> Result<Self> {
        let root = parse_json(manifest_json)?;
        let manifest = parse_manifest(&root)?;
        Self::from_manifest_and_bytes(manifest, bytes)
    }

    /// Parse compile-time embedded bytes whose integrity is already covered by an outer SHA-256
    /// (e.g., Functone Host verifying `plugin.wasm`). Still enforces ALL header, length, dimension,
    /// finiteness, and physical range checks; skips only the redundant inner SHA-256 pass to stay
    /// within strict per-call Wasmtime Fuel limits.
    pub fn from_manifest_json_and_bytes_embedded(
        manifest_json: &str,
        bytes: &[u8],
    ) -> Result<Self> {
        let root = parse_json(manifest_json)?;
        let manifest = parse_manifest(&root)?;
        Self::from_manifest_and_bytes_inner(manifest, bytes, false)
    }

    /// Approximate in-memory footprint of this mode bank's numeric buffers [bytes].
    pub fn memory_bytes(&self) -> usize {
        let m = self.frequencies_hz.len();
        let mix_bytes: usize = self
            .mixing_blocks
            .iter()
            .map(|b| b.indices.len() * 8 + b.c_matrix.len() * 8)
            .sum();
        m * (5 * 8 + 2 * 4 + 1)
            + self.radial_grid.len() * 8
            + self.radial_profiles.len() * 8
            + mix_bytes
    }

    /// Maximum modal `T60 = ln(1000) / sigma_k` across all modes [s].
    pub fn max_t60_s(&self) -> f64 {
        self.decay_rates
            .iter()
            .filter(|&&s| s > 0.0)
            .map(|&s| LN_1000 / s)
            .fold(0.0_f64, f64::max)
    }

    /// Parse and strictly validate binary payload against its manifest.
    pub fn from_manifest_and_bytes(manifest: ModeBankManifest, bytes: &[u8]) -> Result<Self> {
        Self::from_manifest_and_bytes_inner(manifest, bytes, true)
    }

    fn from_manifest_and_bytes_inner(
        manifest: ModeBankManifest,
        bytes: &[u8],
        verify_sha256: bool,
    ) -> Result<Self> {
        if manifest.format_version != FORMAT_VERSION_STR {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported format_version '{}', expected '{FORMAT_VERSION_STR}'",
                manifest.format_version
            )));
        }
        if manifest.binary_endianness != "little" {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported endianness '{}', expected 'little'",
                manifest.binary_endianness
            )));
        }
        if manifest.binary_float_type != "f64" {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported float type '{}', expected 'f64'",
                manifest.binary_float_type
            )));
        }
        if bytes.len() > MAX_BINARY_BYTES {
            return Err(CymbaliumError::InvalidModeData(format!(
                "binary size {} exceeds safety cap {MAX_BINARY_BYTES}",
                bytes.len()
            )));
        }
        if bytes.len() != manifest.binary_byte_length {
            return Err(CymbaliumError::InvalidModeData(format!(
                "binary length mismatch: actual {} != manifest {}",
                bytes.len(),
                manifest.binary_byte_length
            )));
        }
        if verify_sha256 {
            let actual_sha = sha256_hex(bytes);
            if actual_sha != manifest.binary_sha256 {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "binary SHA-256 mismatch: actual {actual_sha} != manifest {}",
                    manifest.binary_sha256
                )));
            }
        }

        let mut cur = BinReader::new(bytes);
        let magic = cur.read_bytes(4)?;
        if magic != BINARY_MAGIC {
            return Err(CymbaliumError::InvalidModeData(
                "invalid binary magic header (expected 'CMYM')".into(),
            ));
        }
        let version = cur.read_u32()?;
        if version != BINARY_VERSION {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported binary version {version}, expected {BINARY_VERSION}"
            )));
        }
        let flags = cur.read_u32()?;
        if flags != 0 {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unsupported non-zero binary flags {flags}"
            )));
        }

        let mode_count = cur.read_u32()? as usize;
        let radial_grid_len = cur.read_u32()? as usize;
        let mixing_block_count = cur.read_u32()? as usize;

        if mode_count == 0 || mode_count > MAX_MODE_COUNT {
            return Err(CymbaliumError::InvalidModeData(format!(
                "mode_count {mode_count} out of range 1..={MAX_MODE_COUNT}"
            )));
        }
        if !(2..=MAX_RADIAL_GRID_LEN).contains(&radial_grid_len) {
            return Err(CymbaliumError::InvalidModeData(format!(
                "radial_grid_len {radial_grid_len} out of range 2..={MAX_RADIAL_GRID_LEN}"
            )));
        }
        if mixing_block_count > MAX_MIXING_BLOCKS {
            return Err(CymbaliumError::InvalidModeData(format!(
                "mixing_block_count {mixing_block_count} exceeds cap {MAX_MIXING_BLOCKS}"
            )));
        }
        if mode_count != manifest.mode_count
            || radial_grid_len != manifest.radial_grid_len
            || mixing_block_count != manifest.mixing_block_count
        {
            return Err(CymbaliumError::InvalidModeData(
                "binary header dimensions do not match JSON manifest".into(),
            ));
        }

        let frequencies_hz = cur.read_f64_vec(mode_count, "frequencies_hz")?;
        let decay_rates = cur.read_f64_vec(mode_count, "decay_rates")?;
        let excitation_gains = cur.read_f64_vec(mode_count, "excitation_gains")?;
        let initial_phases = cur.read_f64_vec(mode_count, "initial_phases")?;
        let radiation_weights = cur.read_f64_vec(mode_count, "radiation_weights")?;
        let nodal_diameters = cur.read_u32_vec(mode_count)?;
        let nodal_circles = cur.read_u32_vec(mode_count)?;
        let angular_parity = cur.read_i8_vec(mode_count)?;
        let radial_grid = cur.read_f64_vec(radial_grid_len, "radial_grid")?;
        let radial_profiles = cur.read_f64_vec(mode_count * radial_grid_len, "radial_profiles")?;

        let mut mixing_blocks = Vec::with_capacity(mixing_block_count);
        for b in 0..mixing_block_count {
            let block_len = cur.read_u32()? as usize;
            if block_len == 0 || block_len > mode_count {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "mixing block {b} has invalid length {block_len}"
                )));
            }
            let raw_idx = cur.read_u32_vec(block_len)?;
            let mut indices = Vec::with_capacity(block_len);
            for idx in raw_idx {
                let iu = idx as usize;
                if iu >= mode_count {
                    return Err(CymbaliumError::InvalidModeData(format!(
                        "mixing block {b} index {iu} >= mode_count {mode_count}"
                    )));
                }
                indices.push(iu);
            }
            let c_matrix = cur.read_f64_vec(block_len * block_len, "c_matrix")?;
            mixing_blocks.push(MixingBlock { indices, c_matrix });
        }

        if cur.remaining() != 0 {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unexpected {} trailing bytes in binary payload",
                cur.remaining()
            )));
        }

        let bank = Self {
            manifest,
            frequencies_hz,
            decay_rates,
            excitation_gains,
            initial_phases,
            radiation_weights,
            nodal_diameters,
            nodal_circles,
            angular_parity,
            radial_grid,
            radial_profiles,
            mixing_blocks,
        };
        bank.validate()?;
        Ok(bank)
    }

    /// Strict physical and numerical sanity validation of all loaded mode parameters.
    pub fn validate(&self) -> Result<ValidationSummary> {
        let m = self.frequencies_hz.len();
        if m == 0 {
            return Err(CymbaliumError::InvalidModeData("empty mode bank".into()));
        }
        let mut min_f = f64::INFINITY;
        let mut max_f = 0.0_f64;
        let mut min_t60 = f64::INFINITY;
        let mut max_t60 = 0.0_f64;

        for k in 0..m {
            let f = self.frequencies_hz[k];
            let s = self.decay_rates[k];
            if !f.is_finite() || f <= 0.0 {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "mode {k} has invalid frequency {f}"
                )));
            }
            let omega_0 = 2.0 * std::f64::consts::PI * f;
            if !s.is_finite() || s <= 0.0 || s >= omega_0 {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "mode {k} has non-underdamped or invalid decay rate {s} (omega_0={omega_0})"
                )));
            }
            let p = self.angular_parity[k];
            if !matches!(p, -1..=1) {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "mode {k} has invalid angular_parity {p} (expected -1, 0, or 1)"
                )));
            }
            let t60 = LN_1000 / s;
            min_f = min_f.min(f);
            max_f = max_f.max(f);
            min_t60 = min_t60.min(t60);
            max_t60 = max_t60.max(t60);
        }

        // Radial grid strictly increasing within [0, 1]
        for i in 0..self.radial_grid.len() {
            let r = self.radial_grid[i];
            if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "radial_grid[{i}] = {r} outside [0, 1]"
                )));
            }
            if i > 0 && r <= self.radial_grid[i - 1] {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "radial_grid is not strictly increasing at index {i}"
                )));
            }
        }

        if self.manifest.normalization.output_gain <= 0.0
            || !self.manifest.normalization.output_gain.is_finite()
        {
            return Err(CymbaliumError::InvalidModeData(
                "output_gain must be finite and > 0".into(),
            ));
        }

        Ok(ValidationSummary {
            instrument_id: self.manifest.instrument_id.clone(),
            mode_count: m,
            min_freq_hz: min_f,
            max_freq_hz: max_f,
            min_t60_s: min_t60,
            max_t60_s: max_t60,
            radial_grid_len: self.radial_grid.len(),
            mixing_block_count: self.mixing_blocks.len(),
            binary_bytes: self.manifest.binary_byte_length,
            binary_sha256_verified: true,
        })
    }

    pub fn mode_count(&self) -> usize {
        self.frequencies_hz.len()
    }

    /// Evaluate spatial modal response `phi_k(r, theta)` for all `M` modes.
    ///
    /// Matches Python `ModalBank.spatial_response` and `PerturbedModalBank.spatial_response`
    /// identically (linear radial interpolation + `sqrt(2)` angular normalization + optional
    /// virtual-hammering `C_blk^T` block projection).
    pub fn spatial_response(&self, radius_norm: f64, angle_rad: f64) -> Vec<f64> {
        let m = self.mode_count();
        let g = self.radial_grid.len();
        let r = radius_norm.clamp(0.0, 1.0);

        // Equivalent to numpy.searchsorted(grid, r, side="right"), clamped to [1, G-1]
        let mut idx_hi = self.radial_grid.partition_point(|&x| x <= r);
        if idx_hi < 1 {
            idx_hi = 1;
        } else if idx_hi >= g {
            idx_hi = g - 1;
        }
        let idx_lo = idx_hi - 1;
        let t =
            (r - self.radial_grid[idx_lo]) / (self.radial_grid[idx_hi] - self.radial_grid[idx_lo]);
        let one_minus_t = 1.0 - t;
        let sqrt2 = std::f64::consts::SQRT_2;

        let mut base = vec![0.0_f64; m];
        for (k, slot) in base.iter_mut().enumerate() {
            let row = k * g;
            let w_r = one_minus_t * self.radial_profiles[row + idx_lo]
                + t * self.radial_profiles[row + idx_hi];
            let ang = match self.angular_parity[k] {
                1 => sqrt2 * ((self.nodal_diameters[k] as f64) * angle_rad).cos(),
                -1 => sqrt2 * ((self.nodal_diameters[k] as f64) * angle_rad).sin(),
                _ => 1.0,
            };
            *slot = w_r * ang;
        }

        if self.mixing_blocks.is_empty() {
            return base;
        }

        let mut out = base.clone();
        for blk in &self.mixing_blocks {
            let l = blk.indices.len();
            for col in 0..l {
                let mut acc = 0.0_f64;
                for row in 0..l {
                    acc += blk.c_matrix[row * l + col] * base[blk.indices[row]];
                }
                out[blk.indices[col]] = acc;
            }
        }
        out
    }
}

fn parse_manifest(root: &JsonValue) -> Result<ModeBankManifest> {
    let prov = root.req_obj("provenance")?;
    let geom = root.req_obj("geometry_material")?;
    let norm = root.req_obj("normalization")?;

    Ok(ModeBankManifest {
        format_version: root.req_str("format_version")?,
        instrument_id: root.req_str("instrument_id")?,
        display_name: root.req_str("display_name")?,
        family: root.req_str("family")?,
        description: root.req_str("description")?,
        generator_version: root.req_str("generator_version")?,
        source_artifact_hash: root.req_str("source_artifact_hash")?,
        sample_rate_origin_hz: root.req_u64("sample_rate_origin_hz")? as u32,
        mode_count: root.req_u64("mode_count")? as usize,
        radial_grid_len: root.req_u64("radial_grid_len")? as usize,
        mixing_block_count: root.req_u64("mixing_block_count")? as usize,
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
        geometry_material: GeometryMaterialMeta {
            profile_type: geom.req_str("profile_type")?,
            diameter_m: geom.req_f64("diameter_m")?,
            thickness_summary: geom.req_str("thickness_summary")?,
            density_kg_m3: geom.req_f64("density_kg_m3")?,
            youngs_modulus_pa: geom.req_f64("youngs_modulus_pa")?,
            poissons_ratio: geom.req_f64("poissons_ratio")?,
            shell_mass_kg: geom.req_f64("shell_mass_kg")?,
        },
        normalization: NormalizationContract {
            modal_mass: norm.req_str("modal_mass")?,
            output_gain: norm.req_f64("output_gain")?,
            reference_impulse_scale: norm.req_f64("reference_impulse_scale")?,
            default_contact_time_ms: norm.req_f64("default_contact_time_ms")?,
            bell_radius_norm: norm.req_f64("bell_radius_norm")?,
            bow_radius_norm: norm.req_f64("bow_radius_norm")?,
            edge_radius_norm: norm.req_f64("edge_radius_norm")?,
            stick_hardness_scale: norm.req_f64("stick_hardness_scale")?,
            bell_hardness_scale: norm.req_f64("bell_hardness_scale")?,
            bell_level_trim_db: norm.req_f64("bell_level_trim_db")?,
        },
    })
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(CymbaliumError::InvalidModeData(format!(
                "unexpected EOF while reading {n} bytes at offset {}",
                self.pos
            )));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u32_vec(&mut self, count: usize) -> Result<Vec<u32>> {
        let bytes = self.read_bytes(count * 4)?;
        let (chunks, _) = bytes.as_chunks::<4>();
        let mut out = Vec::with_capacity(count);
        for &chunk in chunks {
            out.push(u32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn read_i8_vec(&mut self, count: usize) -> Result<Vec<i8>> {
        let bytes = self.read_bytes(count)?;
        Ok(bytes.iter().map(|&b| b as i8).collect())
    }

    fn read_f64_vec(&mut self, count: usize, field_name: &str) -> Result<Vec<f64>> {
        let bytes = self.read_bytes(count * 8)?;
        let (chunks, _) = bytes.as_chunks::<8>();
        let mut out = Vec::with_capacity(count);
        for (i, &chunk) in chunks.iter().enumerate() {
            let v = f64::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(CymbaliumError::InvalidModeData(format!(
                    "non-finite f64 in {field_name}[{i}]"
                )));
            }
            out.push(v);
        }
        Ok(out)
    }
}
