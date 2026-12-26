# Cymbalium Mode Bank Format (`cymbalium-modebank-v1` / `CMYM` v1)

Cymbalium separates heavy offline physical precomputation (Kirchhoff–Love analytical plates, axisymmetric Sanders–Koiter Shell FEM, 3D Fresnel radiation, virtual hammering eigen-perturbation) from lightweight runtime synthesis via a simple, versioned two-file mode bank format:

1. **`<instrument_id>.cmym.json`** — Human- and AI-readable JSON manifest
2. **`<instrument_id>.cmym.bin`** — Tightly packed IEEE-754 little-endian binary payload

## 1. JSON Manifest Fields (`*.cmym.json`)

- `format_version`: `"cymbalium-modebank-v1"`
- `instrument_id`, `display_name`, `family`, `description`
- `generator_version`: exporter & `cymbal-lab` version
- `source_artifact_hash`: SHA-256 of the source configuration/compile metadata
- `sample_rate_origin_hz`: reference sample rate used when the modes were selected (e.g. `48000`)
- `mode_count` (`M`), `radial_grid_len` (`G`), `mixing_block_count` (`B`)
- `binary_file`, `binary_endianness` (`"little"`), `binary_float_type` (`"f64"`), `binary_byte_length`, `binary_sha256`
- `provenance`: `origin_phase`, `physical_model`, `calibration_basis`, `license_status`, `redistribution_note`
- `geometry_material`: `profile_type`, `diameter_m`, `thickness_summary`, `density_kg_m3`, `youngs_modulus_pa`, `poissons_ratio`, `shell_mass_kg`
- `normalization`: `modal_mass` (`"unit_modal_mass"`), `output_gain`, `reference_impulse_scale`, `default_contact_time_ms`, default zone radii, hardness scales, `bell_level_trim_db`

## 2. Binary Layout (`*.cmym.bin`)

All multi-byte integers and floats are **little-endian** (`<u32`, `<f64` IEEE-754).

| Offset / Order | Field | Type | Size | Validation Rule |
| :--- | :--- | :--- | :---: | :--- |
| 0..4 | `magic` | `[u8; 4]` | 4 B | Must equal `b"CMYM"` |
| 4..8 | `version` | `u32` | 4 B | Must equal `1` |
| 8..12 | `flags` | `u32` | 4 B | Must equal `0` (reserved) |
| 12..16 | `mode_count` (`M`) | `u32` | 4 B | `1 <= M <= 8192`, matches manifest |
| 16..20 | `radial_grid_len` (`G`) | `u32` | 4 B | `2 <= G <= 1024`, matches manifest |
| 20..24 | `mixing_block_count` (`B`) | `u32` | 4 B | `0 <= B <= 256`, matches manifest |
| Body 1 | `frequencies_hz` | `[f64; M]` | `8M` B | Finite, `> 0.0` |
| Body 2 | `decay_rates` | `[f64; M]` | `8M` B | Finite, `0 < sigma < 2*pi*f` (underdamped) |
| Body 3 | `excitation_gains` | `[f64; M]` | `8M` B | Finite |
| Body 4 | `initial_phases` | `[f64; M]` | `8M` B | Finite |
| Body 5 | `radiation_weights` | `[f64; M]` | `8M` B | Finite |
| Body 6 | `nodal_diameters` | `[u32; M]` | `4M` B | Circumferential wavenumber `n` of base spatial basis |
| Body 7 | `nodal_circles` | `[u32; M]` | `4M` B | Radial order `s` |
| Body 8 | `angular_parity` | `[i8; M]` | `M` B | Must be `-1` (sin), `0` (axisym), or `+1` (cos) |
| Body 9 | `radial_grid` | `[f64; G]` | `8G` B | Finite, in `[0, 1]`, strictly increasing |
| Body 10 | `radial_profiles` | `[f64; M*G]` | `8MG` B | Row-major `M x G`, finite |
| Body 11 | `mixing_blocks[0..B]` | repeated | variable | Each block: `L: u32` (`1 <= L <= M`), `indices: [u32; L]` (each `< M`), `c_matrix: [f64; L*L]` (row-major, finite) |

## 3. Hard Safety Limits & Integrity Checks

- Maximum binary payload size: **64 MiB** (`67,108,864` bytes).
- Exact byte-length match against `manifest.binary_byte_length` AND **zero trailing bytes** after parsing.
- Mandatory **SHA-256 verification** (`cymbalium_core::sha256`) of the entire `.cmym.bin` file against `manifest.binary_sha256`.
- Any NaN, Inf, non-monotonic radial grid, non-underdamped decay rate, out-of-bounds index, or invalid parity fails load immediately with `CymbaliumError::InvalidModeData`.

## 4. Spatial Evaluation with Virtual Hammering Mixing Blocks

For a strike at `(r, theta)`:
1. Evaluate base polar mode shape `base[k] = W_k(r) * ang_k(theta)` using linear interpolation along `radial_grid` and `ang_k = 1` (`parity=0`), `sqrt(2)*cos(n*theta)` (`parity=+1`), or `sqrt(2)*sin(n*theta)` (`parity=-1`).
2. For each virtual-hammering mixing block `(indices, C_blk)` of size `L`:
   `out[indices[j]] = sum_{i=0..L-1} C_blk[i * L + j] * base[indices[i]]` (exact equivalent of `C_blk.T @ base[indices]`).

This represents both unperturbed analytical plates (`B = 0`) and hybridized virtual-hammered shells (`B > 0`) with zero approximation error.
